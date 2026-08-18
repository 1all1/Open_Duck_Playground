#!/usr/bin/env bash
# Run one immutable Training image directly on a GPU CVM.
set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

TASK_LABEL=open-duck.task=cloud-training-direct
MODE=
TRAINING_IMAGE=
EVIDENCE_DIR=
OUTPUT_VOLUME=
CLEANUP=0

usage() {
  cat >&2 <<'EOF'
Usage: run_direct_acceptance.sh --mode short|formal --training-image DIGEST_REF \
  --evidence-dir ABS_PATH --output-volume NAME [--cleanup]
EOF
  exit 2
}

while (($#)); do
  case "$1" in
    --mode) MODE=${2:?missing value for --mode}; shift 2 ;;
    --training-image) TRAINING_IMAGE=${2:?missing value for --training-image}; shift 2 ;;
    --evidence-dir) EVIDENCE_DIR=${2:?missing value for --evidence-dir}; shift 2 ;;
    --output-volume) OUTPUT_VOLUME=${2:?missing value for --output-volume}; shift 2 ;;
    --cleanup) CLEANUP=1; shift ;;
    -h|--help) usage ;;
    *) printf '[direct] unknown argument: %s\n' "$1" >&2; usage ;;
  esac
done

[[ "$MODE" == short || "$MODE" == formal ]] || usage
[[ -n "$TRAINING_IMAGE" && -n "$EVIDENCE_DIR" && -n "$OUTPUT_VOLUME" ]] || usage
[[ "$EVIDENCE_DIR" = /* ]] || die "evidence directory must be an absolute Linux path"
[[ "$OUTPUT_VOLUME" =~ ^open-duck-[a-z0-9][a-z0-9_.-]{0,80}$ ]] || die "unsafe output volume name"
require_digest_ref "$TRAINING_IMAGE"
require_command docker
require_command date
require_command python3

mkdir -p "$EVIDENCE_DIR"
EVIDENCE_LOG="$EVIDENCE_DIR/commands.jsonl"
: >"$EVIDENCE_LOG"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
CONTAINER_NAME="open-duck-direct-${RUN_ID,,}"
RUN_LABEL="open-duck.run_id=$RUN_ID"

if [[ "$MODE" == short ]]; then
  NUM_TIMESTEPS=1638400
  NUM_EVALS=2
  NUM_ENVS=512
  SIM2SIM_ENABLED=0
  SIM2SIM_DURATION_SECONDS=0
else
  NUM_TIMESTEPS=22937600
  NUM_EVALS=15
  NUM_ENVS=2048
  SIM2SIM_ENABLED=1
  SIM2SIM_DURATION_SECONDS=30
fi

printf '{"schema":"open-duck-cloud-training-direct/v1","run_id":%s,"mode":%s,"training_image":%s,"output_volume":%s,"utc":%s}\n' \
  "$(json_quote "$RUN_ID")" "$(json_quote "$MODE")" "$(json_quote "$TRAINING_IMAGE")" \
  "$(json_quote "$OUTPUT_VOLUME")" "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/run.json"
printf 'MODE=%s\nNUM_TIMESTEPS=%s\nNUM_EVALS=%s\nNUM_ENVS=%s\nSIM2SIM_ENABLED=%s\nSIM2SIM_DURATION_SECONDS=%s\n' \
  "$MODE" "$NUM_TIMESTEPS" "$NUM_EVALS" "$NUM_ENVS" "$SIM2SIM_ENABLED" \
  "$SIM2SIM_DURATION_SECONDS" >"$EVIDENCE_DIR/config.env"

if docker volume inspect "$OUTPUT_VOLUME" >/dev/null 2>&1; then
  volume_labels=$(docker volume inspect "$OUTPUT_VOLUME" --format '{{json .Labels}}')
  [[ "$volume_labels" == *"\"open-duck.task\":\"cloud-training-direct\""* ]] || \
    die "existing output volume has a different task label"
  [[ "$volume_labels" == *"\"open-duck.run_id\":\"$RUN_ID\""* ]] || \
    die "existing output volume has a different run label"
else
  docker volume create --label "$TASK_LABEL" --label "$RUN_LABEL" "$OUTPUT_VOLUME" >/dev/null
fi

run_and_record image_pull docker pull "$TRAINING_IMAGE" || die "immutable Training image pull failed"
repo_digests=$(docker image inspect "$TRAINING_IMAGE" --format '{{json .RepoDigests}}') || \
  die "Training image cannot be inspected: $TRAINING_IMAGE"
printf '%s\n' "$repo_digests" >"$EVIDENCE_DIR/training-repo-digests.json"
grep -F -- "$TRAINING_IMAGE" "$EVIDENCE_DIR/training-repo-digests.json" >/dev/null || \
  die "Training image RepoDigests did not contain requested digest"

docker_run_args=(
  run --name "$CONTAINER_NAME" --detach
  --gpus all
  --network none
  --read-only
  --cap-drop ALL
  --security-opt no-new-privileges
  --pids-limit 4096
  --shm-size 16g
  --label "$TASK_LABEL"
  --label "$RUN_LABEL"
  --volume "${OUTPUT_VOLUME}:/opt/training_output"
  --env "TASK_ID=$RUN_ID"
  --env "OUTPUT_DIR=/opt/training_output"
  --env "NUM_TIMESTEPS=$NUM_TIMESTEPS"
  --env "NUM_EVALS=$NUM_EVALS"
  --env "NUM_ENVS=$NUM_ENVS"
  --env "SIM2SIM_ENABLED=$SIM2SIM_ENABLED"
  --env "SIM2SIM_DURATION_SECONDS=$SIM2SIM_DURATION_SECONDS"
  "$TRAINING_IMAGE"
)

set +e
container_id=$(docker "${docker_run_args[@]}" 2>"$EVIDENCE_DIR/docker-run.stderr")
launch_rc=$?
set -e
if (( launch_rc != 0 )); then
  printf '{"schema":"open-duck-cloud-training-direct-failure/v1","phase":"launch","exit":%d,"utc":%s}\n' \
    "$launch_rc" "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/failure.json"
  exit "$launch_rc"
fi
printf '%s\n' "$container_id" >"$EVIDENCE_DIR/container-id"

set +e
wait_result=$(docker wait "$CONTAINER_NAME" 2>"$EVIDENCE_DIR/docker-wait.stderr")
wait_rc=$?
set -e
[[ "$wait_result" =~ ^[0-9]+$ ]] || wait_result=125
docker logs "$CONTAINER_NAME" >"$EVIDENCE_DIR/container.log" 2>&1 || true
docker inspect "$CONTAINER_NAME" >"$EVIDENCE_DIR/docker-inspect.json" 2>&1 || true
printf '{"schema":"open-duck-container-result/v1","Image":%s,"ExitCode":%s,"OOMKilled":%s,"Labels":{"open-duck.task":%s,"open-duck.run_id":%s},"utc":%s}\n' \
  "$(json_quote "$TRAINING_IMAGE")" "$wait_result" \
  "$(docker inspect "$CONTAINER_NAME" --format '{{json .State.OOMKilled}}' 2>/dev/null || printf 'null')" \
  "$(json_quote "cloud-training-direct")" "$(json_quote "$RUN_ID")" "$(json_quote "$(utc_now)")" \
  >"$EVIDENCE_DIR/container-result.json"

if (( wait_rc != 0 || wait_result != 0 )); then
  printf '{"schema":"open-duck-cloud-training-direct-failure/v1","phase":"training","exit":%s,"oom_killed":%s,"utc":%s}\n' \
    "$wait_result" "$(docker inspect "$CONTAINER_NAME" --format '{{json .State.OOMKilled}}' 2>/dev/null || printf 'null')" \
    "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/failure.json"
  exit 1
fi

# adaptive_train refuses to write its first manifest until checkpoint, ONNX
# parity, and Sim2Sim gates pass. Formal mode then calls the image's explicit
# split-process finalizer against immutable hard-link snapshots before success.
if [[ "$MODE" == formal ]]; then
  set +e
  docker run --rm --gpus all --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --pids-limit 4096 --shm-size 16g \
    --volume "${OUTPUT_VOLUME}:/opt/training_output" \
    --entrypoint /bin/bash "$TRAINING_IMAGE" -lc '
      set -Eeuo pipefail
      root=/opt/training_output
      training=/opt/training_output/.finalizer-training
      sim2sim=/opt/training_output/.finalizer-sim2sim
      finalized=/opt/training_output/.finalized
      mkdir -p "$training" "$sim2sim" "$finalized"
      for path in "$root"/*; do
        [[ "$path" == "$training" || "$path" == "$sim2sim" || "$path" == "$finalized" ]] && continue
        cp -al "$path" "$training/"
        cp -al "$path" "$sim2sim/"
      done
      python3.11 -m trainer.finalize_acceptance \
        --training-output "$training" \
        --sim2sim-output "$sim2sim" \
        --output-dir "$finalized"
      cp -a "$finalized"/. "$root"/
      rm -rf "$training" "$sim2sim" "$finalized"
    ' >"$EVIDENCE_DIR/finalizer-validation.log" 2>&1
  finalizer_rc=$?
  set -e
  if (( finalizer_rc != 0 )); then
      printf '{"schema":"open-duck-cloud-training-direct-failure/v1","phase":"finalizer","utc":%s}\n' \
        "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/failure.json"
      exit 1
  fi
else
  docker run --rm --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --volume "${OUTPUT_VOLUME}:/opt/training_output:ro" \
    --entrypoint python3.11 "$TRAINING_IMAGE" -c \
    'from pathlib import Path; p=Path("/opt/training_output"); assert (p/"checkpoints").exists(); assert (p/"onnx/best.onnx").is_file(); assert (p/"onnx/final.onnx").is_file()' \
    >"$EVIDENCE_DIR/short-validation.log" 2>&1 || {
      printf '{"schema":"open-duck-cloud-training-direct-failure/v1","phase":"short-validation","utc":%s}\n' \
        "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/failure.json"
      exit 1
    }
fi

printf '{"schema":"open-duck-cloud-training-direct-success/v1","run_id":%s,"mode":%s,"image":%s,"manifest_verified":%s,"utc":%s}\n' \
  "$(json_quote "$RUN_ID")" "$(json_quote "$MODE")" "$(json_quote "$TRAINING_IMAGE")" \
  "$(if [[ "$MODE" == formal ]]; then printf true; else printf false; fi)" \
  "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/success.json"

if (( CLEANUP == 1 )); then
  labels=$(docker inspect "$CONTAINER_NAME" --format '{{json .Config.Labels}}')
  [[ "$labels" == *"\"open-duck.task\":\"cloud-training-direct\""* ]] || die "refusing container cleanup: task label mismatch"
  [[ "$labels" == *"\"open-duck.run_id\":\"$RUN_ID\""* ]] || die "refusing container cleanup: run label mismatch"
  docker rm "$CONTAINER_NAME" >/dev/null
  safe_cleanup_resource "$OUTPUT_VOLUME" "cloud-training-direct" "$RUN_ID"
fi

printf '[direct] PASS: %s run %s; evidence written to %s\n' "$MODE" "$RUN_ID" "$EVIDENCE_DIR"
