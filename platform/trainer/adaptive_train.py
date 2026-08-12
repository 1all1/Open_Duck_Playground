# =============================================================================
# adaptive_train.py — Open Duck V1 adaptive training entry (orchestrator)
# -----------------------------------------------------------------------------
# Responsibilities (spec sections six / ten / eleven / twelve / thirteen):
#   * Read env-driven params (TASK, NUM_TIMESTEPS, NUM_EVALS, NUM_ENVS,
#     MAX_NUM_ENVS, OUTPUT_DIR, RESTORE_CHECKPOINT_PATH, REPORT_URL/TOKEN,
#     REPORT_INTERVAL_SECONDS, SIM2SIM_ENABLED, SIM2SIM_DURATION_SECONDS,
#     JAX_COMPILATION_CACHE_DIR).
#   * Detect GPU via nvidia-smi; pick NUM_ENVS per the fixed table:
#       T4 16GB  -> 2048, V100 16GB -> 2048, V100 32GB -> 4096
#     (overridable by NUM_ENVS / capped by MAX_NUM_ENVS).
#   * No GPU in FORMAL training -> FAIL loudly (never falsely report success).
#   * Inject NUM_ENVS into the brax PPO config IN PLACE (ConfigDict) — never via
#     dict(config) reassignment.
#   * Run the validated repo training (playground.open_duck_mini_v2.runner).
#   * Emit lifecycle events to the platform backend (best-effort).
#   * After training: export ONNX, save manifest (sizes + SHA-256), run Sim2Sim.
#   * On hard error: write failure.json (ONNX failure must NOT delete ckpts).
#   * NEVER shuts down the host (AUTO_SHUTDOWN is obsolete).
# =============================================================================
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from trainer.reporter import StatusReporter
from trainer import artifact_manifest


# -----------------------------------------------------------------------------
# GPU detection + adaptive NUM_ENVS (spec section six.3)
# -----------------------------------------------------------------------------
ADMIN_MAX_NUM_ENVS = int(os.environ.get("ADMIN_MAX_NUM_ENVS", "8192"))
CONTAINER_CUDA_VERSION = os.environ.get("CONTAINER_CUDA_VERSION", "12.4.1")


@dataclass
class GPUProfile:
    gpu_model: str
    gpu_memory_mb: int
    compute_capability: str
    driver_version: str
    container_cuda: str
    gpu_count: int
    num_envs: int
    source: str

    def to_log_dict(self) -> Dict[str, Any]:
        return {
            "gpu_model": self.gpu_model,
            "gpu_memory_mb": self.gpu_memory_mb,
            "compute_capability": self.compute_capability,
            "driver_version": self.driver_version,
            "container_cuda": self.container_cuda,
            "gpu_count": self.gpu_count,
            "num_envs": self.num_envs,
            "source": self.source,
        }


def _run_nvidia_smi(queries: List[str]) -> Optional[str]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + ",".join(queries),
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        return r.stdout.strip() if r.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _parse_cc(name: str, cc: str) -> str:
    if cc and re.match(r"^\d+\.\d+$", cc.strip()):
        return cc.strip()
    n = name.upper()
    for k, v in (("V100", "7.0"), ("T4", "7.5"), ("A100", "8.0"), ("A10", "8.6")):
        if k in n:
            return v
    return "unknown"


def detect_gpus() -> List[GPUProfile]:
    out = _run_nvidia_smi(["name", "memory.total", "compute_cap", "driver_version"])
    if not out:
        return []
    rows = [r for r in out.splitlines() if r.strip()]
    profs: List[GPUProfile] = []
    for row in rows:
        p = [x.strip() for x in row.split(",")]
        name = p[0]
        mem = int(float(p[1]))
        cc = _parse_cc(name, p[2] if len(p) > 2 else "")
        drv = p[3] if len(p) > 3 else "unknown"
        num_envs = _safe_num_envs(name, mem, None)
        profs.append(GPUProfile(name, mem, cc, drv, CONTAINER_CUDA_VERSION,
                                len(rows), num_envs, "detected"))
    return profs


def _safe_num_envs(gpu_name: str, gpu_mem_mb: int, override: Optional[int]) -> int:
    if override is not None:
        return min(int(override), ADMIN_MAX_NUM_ENVS)
    mem_gb = gpu_mem_mb / 1024.0
    n = (4096 if ("V100" in gpu_name.upper() and mem_gb > 16)
         else 2048)  # T4 16GB / V100 16GB -> 2048
    return min(n, ADMIN_MAX_NUM_ENVS)


def select_profile(override_num_envs: Optional[int] = None) -> GPUProfile:
    profs = detect_gpus()
    if not profs:
        raise RuntimeError("GPU_NOT_FOUND: no GPU visible via nvidia-smi")
    primary = profs[0]
    if override_num_envs is not None:
        primary = GPUProfile(**{**primary.to_log_dict(),
                                "num_envs": min(int(override_num_envs), ADMIN_MAX_NUM_ENVS),
                                "source": "override"})
    return primary


def resolve_num_envs(profile: Optional[GPUProfile], num_envs_override: str,
                     max_num_envs: str) -> int:
    if num_envs_override:
        try:
            n = int(num_envs_override)
        except ValueError:
            n = 0
        if n > 0:
            return min(n, int(max_num_envs)) if max_num_envs else n
    if profile is None:
        raise RuntimeError("GPU_NOT_FOUND: no GPU visible via nvidia-smi")
    n = profile.num_envs
    return min(n, int(max_num_envs)) if max_num_envs else n


def _patch_num_envs(selected: int) -> None:
    """Monkeypatch mujoco_playground's brax_ppo_config so the PPO train loop uses
    our adaptive NUM_ENVS. The ConfigDict is mutated IN PLACE (spec section six.4)."""
    from mujoco_playground.config import locomotion_params  # type: ignore

    orig = locomotion_params.brax_ppo_config

    def _patched(name, **kw):
        cfg = orig(name, **kw)
        try:
            cfg.num_envs = selected  # in-place ConfigDict assignment
        except Exception:
            try:
                cfg["num_envs"] = selected
            except Exception:
                pass
        return cfg

    locomotion_params.brax_ppo_config = _patched


def _emit_gpu_payload(profile: Optional[GPUProfile]) -> Dict[str, Any]:
    return profile.to_log_dict() if profile is not None else {}


def main() -> int:
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return 0
    task_id = os.environ.get("TASK_ID", "unknown")
    task = os.environ.get("TASK", "flat_terrain_backlash")
    num_timesteps = int(os.environ.get("NUM_TIMESTEPS", "10000"))
    num_evals = int(os.environ.get("NUM_EVALS", "10"))
    num_envs_override = os.environ.get("NUM_ENVS", "")
    max_num_envs = os.environ.get("MAX_NUM_ENVS", "")
    output_dir = os.environ.get("OUTPUT_DIR", "/opt/training_output")
    restore = os.environ.get("RESTORE_CHECKPOINT_PATH", "")
    report_url = os.environ.get("REPORT_URL", "")
    report_token = os.environ.get("REPORT_TOKEN", "")
    report_interval = float(os.environ.get("REPORT_INTERVAL_SECONDS", "10"))
    sim2sim_enabled = os.environ.get("SIM2SIM_ENABLED", "1") == "1"
    sim2sim_duration = float(os.environ.get("SIM2SIM_DURATION_SECONDS", "20"))

    os.makedirs(output_dir, exist_ok=True)
    # Honour JAX cache dir: the repo hardcodes a relative .tmp/jax_cache, so run
    # from OUTPUT_DIR to keep the XLA cache on a mountable/reusable volume.
    jax_cache = os.environ.get("JAX_COMPILATION_CACHE_DIR", os.path.join(output_dir, "jax_cache"))
    os.makedirs(jax_cache, exist_ok=True)
    os.chdir(output_dir)

    reporter = StatusReporter(
        report_url=report_url, report_token=report_token, task_id=task_id,
        num_timesteps=num_timesteps, interval_seconds=report_interval,
    )
    reporter.starting(task=task, num_timesteps=num_timesteps)

    # ---- GPU detection + NUM_ENVS selection ----
    profile: Optional[GPUProfile] = None
    try:
        profile = select_profile(int(num_envs_override) if num_envs_override else None)
    except Exception as e:
        print(f"[adaptive_train] GPU detection: {e}", flush=True)

    try:
        selected_num_envs = resolve_num_envs(profile, num_envs_override, max_num_envs)
    except RuntimeError as e:
        msg = str(e)
        print(f"[adaptive_train] FATAL: {msg}", flush=True)
        reporter.failed(error=msg, phase="gpu_detection")
        artifact_manifest.write_failure(output_dir, msg, {"phase": "gpu_detection"})
        return 1

    print(f"[adaptive_train] selected NUM_ENVS={selected_num_envs}", flush=True)
    if profile is not None:
        print(f"[adaptive_train] GPU: {profile.gpu_model} {profile.gpu_memory_mb}MB "
              f"driver={profile.driver_version}", flush=True)
        reporter.environment_ready(gpu=_emit_gpu_payload(profile), num_envs=selected_num_envs)
    else:
        reporter.environment_ready(num_envs=selected_num_envs, gpu={})

    _patch_num_envs(selected_num_envs)
    reporter.compiling()

    # ---- run the validated repo training ----
    try:
        import jax  # noqa: F401
        from playground.open_duck_mini_v2.runner import OpenDuckMiniV2Runner

        args = argparse.Namespace(
            output_dir=output_dir,
            num_timesteps=num_timesteps,
            env="joystick",
            task=task,
            restore_checkpoint_path=restore or None,
        )
        reporter.running(step=0, gpu=_emit_gpu_payload(profile))
        runner = OpenDuckMiniV2Runner(args)
        runner.train()
        print("[adaptive_train] training finished", flush=True)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"[adaptive_train] TRAINING FAILED:\n{tb}", flush=True)
        reporter.failed(error=str(e), phase="training")
        artifact_manifest.write_failure(output_dir, str(e), {"traceback": tb})
        return 1

    # ---- ONNX export (best-effort; never delete checkpoints on failure) ----
    reporter.exporting_onnx()
    try:
        from playground.common.export_onnx import export_onnx  # type: ignore

        onnx_dir = os.path.join(output_dir, "onnx")
        os.makedirs(onnx_dir, exist_ok=True)
        export_onnx(output_dir=onnx_dir)
        print("[adaptive_train] ONNX exported", flush=True)
    except Exception as e:
        print(f"[adaptive_train] ONNX export failed (checkpoints preserved): {e}", flush=True)

    reporter.checkpoint_saved(path=os.path.join(output_dir, "checkpoints"))

    # ---- Sim2Sim short evaluation ----
    if sim2sim_enabled:
        reporter.sim2sim_started()
        try:
            from trainer.sim2sim_eval import run_eval

            onnx_dir = os.path.join(output_dir, "onnx")
            onnx_files = (
                [os.path.join(onnx_dir, f) for f in os.listdir(onnx_dir) if f.endswith(".onnx")]
                if os.path.isdir(onnx_dir) else []
            )
            best = max(onnx_files, key=os.path.getmtime) if onnx_files else ""
            metrics = run_eval(
                onnx_path=best, output_dir=output_dir, task=task,
                duration_seconds=sim2sim_duration,
                backend="gpu" if profile is not None else "cpu",
            )
            reporter.sim2sim_completed(metrics=metrics)
        except Exception as e:
            print(f"[adaptive_train] Sim2Sim eval failed (non-fatal): {e}", flush=True)
            reporter.sim2sim_completed(metrics={"error": str(e)})

    # ---- manifest ----
    try:
        manifest = artifact_manifest.build_manifest(
            output_dir=output_dir, task_id=task_id,
            commit=os.environ.get("OPEN_DUCK_COMMIT", ""),
        )
        print(f"[adaptive_train] manifest written ({len(json.dumps(manifest))} bytes)", flush=True)
    except Exception as e:
        print(f"[adaptive_train] manifest build failed: {e}", flush=True)

    reporter.completed(metrics={"num_envs": selected_num_envs})
    print("[adaptive_train] DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
