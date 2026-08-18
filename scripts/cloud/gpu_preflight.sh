#!/usr/bin/env bash
# Auditable host/container GPU preflight. Intended to run on Ubuntu CVM only.
set -Eeuo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=common.sh
source "$SCRIPT_DIR/common.sh"

TRAINING_IMAGE=
EVIDENCE_DIR=

usage() {
  cat >&2 <<'EOF'
Usage: gpu_preflight.sh --training-image DIGEST_REF --evidence-dir ABS_PATH
Environment: CUDA_BASE_IMAGE must be an immutable @sha256 image reference.
EOF
  exit 2
}

while (($#)); do
  case "$1" in
    --training-image) TRAINING_IMAGE=${2:?missing value for --training-image}; shift 2 ;;
    --evidence-dir) EVIDENCE_DIR=${2:?missing value for --evidence-dir}; shift 2 ;;
    -h|--help) usage ;;
    *) printf '[preflight] unknown argument: %s\n' "$1" >&2; usage ;;
  esac
done

[[ -n "$TRAINING_IMAGE" && -n "$EVIDENCE_DIR" ]] || usage
[[ "$EVIDENCE_DIR" = /* ]] || die "evidence directory must be an absolute Linux path"
require_digest_ref "$TRAINING_IMAGE"
[[ -n "${CUDA_BASE_IMAGE:-}" ]] || die "CUDA_BASE_IMAGE is required and must be immutable"
require_digest_ref "$CUDA_BASE_IMAGE"

for required in awk cat date df docker free grep nvidia-smi python3 sha256sum uname; do
  require_command "$required"
done

mkdir -p "$EVIDENCE_DIR"
EVIDENCE_LOG="$EVIDENCE_DIR/commands.jsonl"
: >"$EVIDENCE_LOG"
printf '{"schema":"open-duck-cloud-gpu-preflight/v1","utc":%s,"training_image":%s}\n' \
  "$(json_quote "$(utc_now)")" "$(json_quote "$TRAINING_IMAGE")" >"$EVIDENCE_DIR/preflight.json"

probe() {
  local name=$1 output=$EVIDENCE_DIR/$1.txt
  shift
  set +e
  run_and_record "$name" "$@" >"$output" 2>&1
  local rc=$?
  set -e
  cat "$output"
  return "$rc"
}

probe uname uname -a || die "uname probe failed"
probe os_release cat /etc/os-release || die "/etc/os-release probe failed"
probe gpu nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi probe failed"
probe docker_version docker version || die "docker version probe failed"
probe docker_info docker info || die "docker info probe failed"
probe docker_system_info docker system info || die "docker system info probe failed"
probe docker_runtimes docker info --format '{{json .Runtimes}}' || die "Docker runtimes probe failed"
probe disk df -h "$EVIDENCE_DIR" || die "disk probe failed"
probe memory free -h || die "memory probe failed"

available_kib=$(free -k | awk '/^Mem:/ {print $7; exit}')
[[ "$available_kib" =~ ^[0-9]+$ ]] || die "could not parse available system memory"
if (( available_kib < 24 * 1024 * 1024 )); then
  die "system memory is below 24 GiB fail-stop threshold"
fi

available_disk_kib=$(df -Pk "$EVIDENCE_DIR" | awk 'NR==2 {print $4}')
[[ "$available_disk_kib" =~ ^[0-9]+$ ]] || die "could not parse available disk space"
if (( available_disk_kib < 80 * 1024 * 1024 )); then
  die "disk available space is below 80 GiB fail-stop threshold"
fi

probe cuda_base nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || \
  die "CUDA base image host probe failed"
probe cuda_container docker run --rm --gpus all --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges "$CUDA_BASE_IMAGE" nvidia-smi || die "CUDA base image probe failed"

repo_digests=$(docker image inspect "$TRAINING_IMAGE" --format '{{json .RepoDigests}}') || \
  die "Training image cannot be inspected: $TRAINING_IMAGE"
printf '%s\n' "$repo_digests" >"$EVIDENCE_DIR/training-repo-digests.json"
grep -F -- "$TRAINING_IMAGE" "$EVIDENCE_DIR/training-repo-digests.json" >/dev/null || \
  die "Training image RepoDigests did not contain the requested digest"

probe training_jax docker run --rm --gpus all --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges "$TRAINING_IMAGE" python3.11 -c \
  'import jax; devices=jax.devices(); print(devices); assert any(type(device).__name__ == "CudaDevice" for device in devices)' || \
  die "Training image JAX probe did not expose a CudaDevice"

printf '{"schema":"open-duck-cloud-gpu-preflight/v1","passed":true,"training_image":%s,"utc":%s}\n' \
  "$(json_quote "$TRAINING_IMAGE")" "$(json_quote "$(utc_now)")" >"$EVIDENCE_DIR/preflight-result.json"
printf '[preflight] PASS: evidence written to %s\n' "$EVIDENCE_DIR"
