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

# The supplied path is a base. Every invocation receives a new UTC/PID
# directory, so a later failed run can never inherit an earlier success.json.
[[ -d "$EVIDENCE_DIR" || ! -e "$EVIDENCE_DIR" ]] || die "evidence path is not a directory"
mkdir -p "$EVIDENCE_DIR"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
EVIDENCE_DIR="$EVIDENCE_DIR/${RUN_ID}-$$"
[[ ! -e "$EVIDENCE_DIR" ]] || die "evidence run directory already exists"
mkdir -p "$EVIDENCE_DIR"

EVIDENCE_LOG="$EVIDENCE_DIR/commands.jsonl"
: >"$EVIDENCE_LOG"
CONTAINER_NAME="open-duck-direct-${RUN_ID,,}-$$"
INIT_NAME="open-duck-volume-init-${RUN_ID,,}-$$"
RUN_LABEL="open-duck.run_id=$RUN_ID"
AUX_CONTAINERS=()
VOLUME_CREATED=0

fail_run() {
  local phase=${1:?failure phase is required}
  local detail=${2:-acceptance failed}
  printf '[direct] FAIL (%s): %s\n' "$phase" "$detail" >&2
  printf '{"schema":"open-duck-cloud-training-direct-failure/v1","phase":%s,"detail":%s,"utc":%s}\n' \
    "$(json_quote "$phase")" "$(json_quote "$detail")" "$(json_quote "$(utc_now)")" \
    >"$EVIDENCE_DIR/failure.json"
  rm -f "$EVIDENCE_DIR/success.json"
  exit 1
}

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

printf '{"schema":"open-duck-cloud-training-direct/v1","run_id":%s,"mode":%s,"training_image":%s,"output_volume":%s,"evidence_dir":%s,"utc":%s}\n' \
  "$(json_quote "$RUN_ID")" "$(json_quote "$MODE")" "$(json_quote "$TRAINING_IMAGE")" \
  "$(json_quote "$OUTPUT_VOLUME")" "$(json_quote "$EVIDENCE_DIR")" "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/run.json"
printf 'MODE=%s\nNUM_TIMESTEPS=%s\nNUM_EVALS=%s\nNUM_ENVS=%s\nSIM2SIM_ENABLED=%s\nSIM2SIM_DURATION_SECONDS=%s\n' \
  "$MODE" "$NUM_TIMESTEPS" "$NUM_EVALS" "$NUM_ENVS" "$SIM2SIM_ENABLED" \
  "$SIM2SIM_DURATION_SECONDS" >"$EVIDENCE_DIR/config.env"

if docker volume inspect "$OUTPUT_VOLUME" >/dev/null 2>&1; then
  volume_labels=$(docker volume inspect "$OUTPUT_VOLUME" --format '{{json .Labels}}') || fail_run volume-inspect "volume label inspection failed"
  [[ "$volume_labels" == *"\"open-duck.task\":\"cloud-training-direct\""* ]] || \
    fail_run volume-label "existing output volume has a different task label"
  [[ "$volume_labels" == *"\"open-duck.run_id\":\"$RUN_ID\""* ]] || \
    fail_run volume-label "existing output volume has a different run label"
else
  docker volume create --label "$TASK_LABEL" --label "$RUN_LABEL" "$OUTPUT_VOLUME" >"$EVIDENCE_DIR/volume-create.log" 2>&1 || \
    fail_run volume-create "named volume creation failed"
  VOLUME_CREATED=1
fi

run_and_record image_pull docker pull "$TRAINING_IMAGE" >"$EVIDENCE_DIR/image-pull.log" 2>&1 || \
  fail_run image-pull "immutable Training image pull failed"
repo_digests=$(docker image inspect "$TRAINING_IMAGE" --format '{{json .RepoDigests}}') || \
  fail_run image-inspect "Training image cannot be inspected"
printf '%s\n' "$repo_digests" >"$EVIDENCE_DIR/training-repo-digests.json"
grep -F -- "$TRAINING_IMAGE" "$EVIDENCE_DIR/training-repo-digests.json" >/dev/null || \
  fail_run image-inspect "Training image RepoDigests did not contain requested digest"

if (( VOLUME_CREATED == 1 )); then
  # A new Docker volume is normally root:root. Initialize only this exact,
  # freshly-created, double-labelled volume, then run Training as duck 1000:1000.
  set +e
  docker run --rm --name "$INIT_NAME" --user 0:0 --network none --read-only \
    --cap-drop ALL --cap-add CHOWN --cap-add FOWNER \
    --security-opt no-new-privileges --label "$TASK_LABEL" --label "$RUN_LABEL" \
    --volume "${OUTPUT_VOLUME}:/opt/training_output" --entrypoint /bin/sh "$TRAINING_IMAGE" \
    /bin/sh -lc 'chown -R 1000:1000 /opt/training_output' \
    >"$EVIDENCE_DIR/volume-init.log" 2>&1
  init_rc=$?
  set -e
  (( init_rc == 0 )) || fail_run volume-init "volume ownership initialization failed"
fi

validate_main_inspect() {
  local inspect_path=$1
  python3 - "$inspect_path" "$TRAINING_IMAGE" "$OUTPUT_VOLUME" "$RUN_ID" <<'PY'
import json
import sys
from pathlib import Path

path, expected_image, expected_volume, expected_run = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
    raise SystemExit("docker inspect must return one JSON object")
item = payload[0]
config = item.get("Config") or {}
state = item.get("State") or {}
host = item.get("HostConfig") or {}
image = config.get("Image") or item.get("Image")
if image != expected_image:
    raise SystemExit(f"inspected image mismatch: {image!r}")
if state.get("ExitCode") != 0:
    raise SystemExit(f"container ExitCode is not zero: {state.get('ExitCode')!r}")
if state.get("OOMKilled") is not False:
    raise SystemExit(f"container OOMKilled is not false: {state.get('OOMKilled')!r}")
labels = config.get("Labels") or {}
if labels.get("open-duck.task") != "cloud-training-direct":
    raise SystemExit("container task label mismatch")
if labels.get("open-duck.run_id") != expected_run:
    raise SystemExit("container run label mismatch")
mounts = item.get("Mounts") or []
mount = next((candidate for candidate in mounts if candidate.get("Destination") == "/opt/training_output"), None)
if not mount or mount.get("Name") != expected_volume or not mount.get("Source"):
    raise SystemExit("output volume mount source/destination mismatch")
if host.get("NetworkMode") != "none":
    raise SystemExit("NetworkMode must be none")
if host.get("ReadonlyRootfs") is not True:
    raise SystemExit("ReadonlyRootfs must be true")
if "ALL" not in (host.get("CapDrop") or []):
    raise SystemExit("CapDrop must contain ALL")
if "no-new-privileges" not in " ".join(host.get("SecurityOpt") or []):
    raise SystemExit("NoNewPrivileges must be enabled")
if host.get("PidsLimit") != 4096:
    raise SystemExit("PidsLimit must be 4096")
if host.get("ShmSize") != 16 * 1024 * 1024 * 1024:
    raise SystemExit("ShmSize must be 16 GiB")
requests = host.get("DeviceRequests") or []
gpu = any(
    request.get("Count") == -1
    and any("gpu" in capability for group in (request.get("Capabilities") or []) for capability in group)
    for request in requests
)
if not gpu:
    raise SystemExit("GPU request is missing")
actual = {
    "Image": image,
    "ExitCode": state["ExitCode"],
    "OOMKilled": state["OOMKilled"],
    "Mounts": [mount],
    "Labels": {"open-duck.task": labels["open-duck.task"], "open-duck.run_id": labels["open-duck.run_id"]},
    "NetworkMode": host["NetworkMode"],
    "ReadonlyRootfs": host["ReadonlyRootfs"],
    "CapDrop": host["CapDrop"],
    "SecurityOpt": host["SecurityOpt"],
    "PidsLimit": host["PidsLimit"],
    "ShmSize": host["ShmSize"],
    "GPURequested": True,
}
print(json.dumps(actual, ensure_ascii=False, sort_keys=True))
PY
}

validate_aux_inspect() {
  local inspect_path=$1
  python3 - "$inspect_path" "$TRAINING_IMAGE" "$OUTPUT_VOLUME" "$RUN_ID" <<'PY'
import json
import sys
from pathlib import Path

path, expected_image, expected_volume, expected_run = sys.argv[1:]
payload = json.loads(Path(path).read_text(encoding="utf-8"))
if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
    raise SystemExit("auxiliary docker inspect must return one JSON object")
item = payload[0]
config = item.get("Config") or {}
image = config.get("Image") or item.get("Image")
if image != expected_image:
    raise SystemExit("auxiliary image mismatch")
labels = config.get("Labels") or {}
if labels.get("open-duck.task") != "cloud-training-direct" or labels.get("open-duck.run_id") != expected_run:
    raise SystemExit("auxiliary labels mismatch")
mount = next((candidate for candidate in (item.get("Mounts") or []) if candidate.get("Destination") == "/opt/training_output"), None)
if not mount or mount.get("Name") != expected_volume or not mount.get("Source"):
    raise SystemExit("auxiliary output mount mismatch")
state = item.get("State") or {}
if state.get("ExitCode") != 0 or state.get("OOMKilled") is not False:
    raise SystemExit("auxiliary exit/OOM mismatch")
print(json.dumps({"Image": image, "ExitCode": state["ExitCode"], "OOMKilled": state["OOMKilled"], "Mounts": [mount], "Labels": {"open-duck.task": labels["open-duck.task"], "open-duck.run_id": labels["open-duck.run_id"]}}, ensure_ascii=False, sort_keys=True))
PY
}

run_auxiliary() {
  local name=$1
  local mount=$2
  local log_path=$3
  shift 3
  AUX_CONTAINERS+=("$name")
  local entrypoint=()
  if [[ "${1:-}" == --entrypoint ]]; then
    entrypoint=(--entrypoint "${2:?missing auxiliary entrypoint}")
    shift 2
  fi
  local argv=(
    run --name "$name" --detach
    --gpus all --network none --read-only --cap-drop ALL
    --security-opt no-new-privileges --pids-limit 4096 --shm-size 16g
    --label "$TASK_LABEL" --label "$RUN_LABEL"
    "${entrypoint[@]}" --volume "$mount" "$TRAINING_IMAGE" "$@"
  )
  set +e
  docker "${argv[@]}" >"$EVIDENCE_DIR/${name}.id" 2>"$log_path.launch"
  local launch_rc=$?
  set -e
  (( launch_rc == 0 )) || fail_run "${name}-launch" "auxiliary container launch failed"
  set +e
  local wait_result
  wait_result=$(docker wait "$name" 2>"$log_path.wait")
  local wait_rc=$?
  set -e
  [[ "$wait_result" =~ ^[0-9]+$ ]] || wait_result=125
  docker logs "$name" >"$log_path" 2>&1 || true
  local inspect_path="$EVIDENCE_DIR/${name}-inspect.json"
  docker inspect "$name" >"$inspect_path" 2>&1 || fail_run "${name}-inspect" "auxiliary docker inspect failed"
  validate_aux_inspect "$inspect_path" >"$EVIDENCE_DIR/${name}-result.json" || \
    fail_run "${name}-inspect" "auxiliary inspected values did not match"
  (( wait_rc == 0 && wait_result == 0 )) || fail_run "$name" "auxiliary container failed"
}

docker_run_args=(
  run --name "$CONTAINER_NAME" --detach --user 1000:1000
  --gpus all --network none --read-only --cap-drop ALL
  --security-opt no-new-privileges --pids-limit 4096 --shm-size 16g
  --label "$TASK_LABEL" --label "$RUN_LABEL"
  --volume "${OUTPUT_VOLUME}:/opt/training_output"
  --env "TASK_ID=$RUN_ID" --env "OUTPUT_DIR=/opt/training_output"
  --env "NUM_TIMESTEPS=$NUM_TIMESTEPS" --env "NUM_EVALS=$NUM_EVALS"
  --env "NUM_ENVS=$NUM_ENVS" --env "SIM2SIM_ENABLED=$SIM2SIM_ENABLED"
  --env "SIM2SIM_DURATION_SECONDS=$SIM2SIM_DURATION_SECONDS"
  "$TRAINING_IMAGE"
)

set +e
container_id=$(docker "${docker_run_args[@]}" 2>"$EVIDENCE_DIR/docker-run.stderr")
launch_rc=$?
set -e
if (( launch_rc != 0 )); then
  fail_run launch "Training container launch failed"
fi
printf '%s\n' "$container_id" >"$EVIDENCE_DIR/container-id"

set +e
wait_result=$(docker wait "$CONTAINER_NAME" 2>"$EVIDENCE_DIR/docker-wait.stderr")
wait_rc=$?
set -e
[[ "$wait_result" =~ ^[0-9]+$ ]] || wait_result=125
docker logs "$CONTAINER_NAME" >"$EVIDENCE_DIR/container.log" 2>&1 || true
inspect_path="$EVIDENCE_DIR/docker-inspect.json"
docker inspect "$CONTAINER_NAME" >"$inspect_path" 2>&1 || fail_run inspect "Training container docker inspect failed"
validate_main_inspect "$inspect_path" >"$EVIDENCE_DIR/container-result.json" || \
  fail_run inspect "Training container inspected values did not match"
(( wait_rc == 0 && wait_result == 0 )) || fail_run training "Training container failed"

if [[ "$MODE" == formal ]]; then
  FINALIZER_SCRIPT='set -Eeuo pipefail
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
python3.11 -m trainer.finalize_acceptance --training-output "$training" --sim2sim-output "$sim2sim" --output-dir "$finalized"
cp -a "$finalized"/. "$root"/
rm -rf "$training" "$sim2sim" "$finalized"'
  run_auxiliary "open-duck-finalizer-${RUN_ID,,}-$$" "${OUTPUT_VOLUME}:/opt/training_output" "$EVIDENCE_DIR/finalizer.log" \
    --entrypoint /bin/bash -lc "$FINALIZER_SCRIPT"
else
  run_auxiliary "open-duck-short-validation-${RUN_ID,,}-$$" "${OUTPUT_VOLUME}:/opt/training_output:ro" "$EVIDENCE_DIR/short-validation.log" \
    --entrypoint python3.11 -c 'from pathlib import Path; p=Path("/opt/training_output"); assert (p/"checkpoints").exists(); assert (p/"onnx/best.onnx").is_file(); assert (p/"onnx/final.onnx").is_file()'
fi

printf '{"schema":"open-duck-cloud-training-direct-success/v1","run_id":%s,"mode":%s,"image":%s,"manifest_verified":%s,"utc":%s}\n' \
  "$(json_quote "$RUN_ID")" "$(json_quote "$MODE")" "$(json_quote "$TRAINING_IMAGE")" \
  "$(if [[ "$MODE" == formal ]]; then printf true; else printf false; fi)" \
  "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/success.json"

cleanup_container() {
  local name=$1
  local labels
  labels=$(docker inspect "$name" --format '{{json .Config.Labels}}') || die "refusing cleanup: inspect failed for $name"
  [[ "$labels" == *"\"open-duck.task\":\"cloud-training-direct\""* ]] || die "refusing cleanup: task label mismatch for $name"
  [[ "$labels" == *"\"open-duck.run_id\":\"$RUN_ID\""* ]] || die "refusing cleanup: run label mismatch for $name"
  docker rm "$name" >/dev/null
}

if (( CLEANUP == 1 )); then
  cleanup_container "$CONTAINER_NAME"
  for auxiliary in "${AUX_CONTAINERS[@]}"; do
    cleanup_container "$auxiliary"
  done
  safe_cleanup_resource "$OUTPUT_VOLUME" "cloud-training-direct" "$RUN_ID"
fi

printf '[direct] PASS: %s run %s; evidence written to %s\n' "$MODE" "$RUN_ID" "$EVIDENCE_DIR"
