#!/usr/bin/env bash
# =============================================================================
# entrypoint.sh — Open Duck V1 training golden image entrypoint
# -----------------------------------------------------------------------------
# Env-driven. Two modes:
#   CPU_SMOKE_ONLY=1  -> run the 14-item CPU acceptance smoke test and exit.
#   (default)         -> run adaptive_train (real PPO on GPU / error if no GPU).
#
# IMPORTANT: this container NEVER shuts down the host. AUTO_SHUTDOWN is obsolete;
# GPU CVM release is the platform backend's / Tencent Cloud scheduler's job.
# =============================================================================
set -u

# ---- normalize / default env ----
export OUTPUT_DIR="${OUTPUT_DIR:-/opt/training_output}"
export TASK="${TASK:-flat_terrain_backlash}"
export NUM_TIMESTEPS="${NUM_TIMESTEPS:-10000}"
export NUM_EVALS="${NUM_EVALS:-10}"
export MAX_NUM_ENVS="${MAX_NUM_ENVS:-}"
export NUM_ENVS="${NUM_ENVS:-}"
export RESTORE_CHECKPOINT_PATH="${RESTORE_CHECKPOINT_PATH:-}"
export REPORT_URL="${REPORT_URL:-}"
export REPORT_TOKEN="${REPORT_TOKEN:-}"
export REPORT_INTERVAL_SECONDS="${REPORT_INTERVAL_SECONDS:-10}"
export SIM2SIM_ENABLED="${SIM2SIM_ENABLED:-1}"
export SIM2SIM_DURATION_SECONDS="${SIM2SIM_DURATION_SECONDS:-30}"
export CPU_SMOKE_ONLY="${CPU_SMOKE_ONLY:-0}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${OUTPUT_DIR}/jax_cache}"

# Auto-generate task id when not supplied.
if [ -z "${TASK_ID:-}" ]; then
  TASK_ID="$(python3.11 -c 'import uuid,sys; print("task-" + uuid.uuid4().hex[:12])')"
fi
export TASK_ID

mkdir -p "${OUTPUT_DIR}" "${JAX_COMPILATION_CACHE_DIR}"

echo "==================================================================="
echo " Open Duck V1 training image"
echo " TASK_ID                = ${TASK_ID}"
echo " TASK                   = ${TASK}"
echo " NUM_TIMESTEPS          = ${NUM_TIMESTEPS}"
echo " NUM_EVALS              = ${NUM_EVALS}"
echo " CPU_SMOKE_ONLY          = ${CPU_SMOKE_ONLY}"
echo " OUTPUT_DIR             = ${OUTPUT_DIR}"
echo " JAX_COMPILATION_CACHE_DIR = ${JAX_COMPILATION_CACHE_DIR}"
echo " REPORT_URL set?        = $([ -n "${REPORT_URL}" ] && echo yes || echo no)"
echo "==================================================================="

if [ "${CPU_SMOKE_ONLY}" = "1" ]; then
  echo "[entrypoint] CPU_SMOKE_ONLY=1 -> running CPU acceptance smoke test"
  exec python3.11 -m trainer.smoke_test
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "[entrypoint] GPU preflight failed: NVIDIA runtime/device is not visible" >&2
  exit 1
fi

if ! python3.11 - <<'PY'
import jax
import sys

devices = jax.devices()
gpu_devices = [device for device in devices if getattr(device, "platform", "") in {"gpu", "cuda"}]
print(f"[entrypoint] JAX devices: {devices}", flush=True)
sys.exit(0 if gpu_devices else 1)
PY
then
  echo "[entrypoint] GPU preflight failed: JAX has no CUDA device" >&2
  exit 1
fi

echo "[entrypoint] launching adaptive training"
exec python3.11 -m trainer.adaptive_train
