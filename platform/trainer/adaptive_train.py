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
from pathlib import Path
from typing import Any, Dict, List, Optional

from trainer.reporter import StatusReporter
from trainer import artifact_manifest
from trainer.checkpoint_verify import (
    select_latest_runner_checkpoint,
    verify_policy_warm_start,
)
from trainer.onnx_parity import (
    StructuredObservationAdapter,
    generate_normalized_observations,
    verify_onnx_parity,
)
from trainer.runtime_compat import prepare_mjx_runtime
from trainer.sim2sim_eval import (
    ACCEPTANCE_DURATION_SECONDS,
    build_acceptance_evidence,
)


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


def _select_latest_onnx_export(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    exports = [
        candidate
        for candidate in root.rglob("*.onnx")
        if candidate.name not in {"best.onnx", "final.onnx"}
    ]
    if not exports:
        raise FileNotFoundError("training did not produce a real ONNX export")
    return max(exports, key=lambda path: path.stat().st_mtime_ns)


def _make_policy_for_restored_checkpoint(make_policy: Any) -> Any:
    """Rehydrate Orbax's serialized normalizer before calling Brax policy code."""

    def restored_policy_factory(params: Any, deterministic: bool = True) -> Any:
        from brax.training import types as training_types
        from brax.training.acme import running_statistics

        normalizer, policy_params, value_params = params
        normalizer_state = running_statistics.RunningStatisticsState(
            mean=normalizer["mean"],
            std=normalizer["std"],
            count=training_types.UInt64(**normalizer["count"]),
            summed_variance=normalizer["summed_variance"],
            std_eps=normalizer["std_eps"],
        )
        return make_policy(
            (normalizer_state, policy_params, value_params), deterministic=deterministic
        )

    return restored_policy_factory


def _run_checkpoint_acceptance(
    output_dir: str | Path, *, checkpoint_path: str | Path, make_policy: Any
) -> Dict[str, Any]:
    root = Path(output_dir)
    checkpoint = Path(checkpoint_path)
    try:
        relative_checkpoint = checkpoint.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError("runner checkpoint must be inside OUTPUT_DIR") from error
    return verify_policy_warm_start(
        checkpoint,
        make_policy=_make_policy_for_restored_checkpoint(make_policy),
        report_path=root / "metrics" / "checkpoint_warm_start.json",
        checkpoint_path_for_manifest=relative_checkpoint,
    )


def _jax_inference_policy(make_policy: Any, params: Any) -> Any:
    import jax

    inference = make_policy(params, deterministic=True)

    def policy(observations: Any) -> Any:
        try:
            result = inference(observations, jax.random.PRNGKey(0))
        except TypeError:
            result = inference(observations)
        return result[0] if isinstance(result, tuple) else result

    return policy


def _record_failure(
    reporter: StatusReporter, output_dir: str, error: Exception, phase: str
) -> int:
    trace = traceback.format_exc()
    print(f"[adaptive_train] {phase.upper()} FAILED:\n{trace}", flush=True)
    reporter.failed(error=str(error), phase=phase)
    artifact_manifest.write_failure(
        output_dir, str(error), {"phase": phase, "traceback": trace}
    )
    return 1


def _prepare_runtime_paths(output_dir: str | Path, repository_root: str | Path) -> Path:
    output = Path(output_dir)
    repository = Path(repository_root)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "jax_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (repository / ".tmp").mkdir(parents=True, exist_ok=True)
    os.chdir(repository)
    return cache


def _configure_jax_cache(cache_dir: str | Path) -> None:
    import jax

    cache = str(Path(cache_dir).resolve())
    os.environ["JAX_COMPILATION_CACHE_DIR"] = cache
    jax.config.update("jax_compilation_cache_dir", cache)


def _call_policy_exporter_from_output_dir(
    original_exporter: Any, output_dir: str | Path, *args: Any, **kwargs: Any
) -> Any:
    """Run the upstream export callback where its relative compatibility file belongs."""
    previous_cwd = os.getcwd()
    try:
        os.chdir(output_dir)
        return original_exporter(*args, **kwargs)
    finally:
        os.chdir(previous_cwd)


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
    sim2sim_duration = float(
        os.environ.get("SIM2SIM_DURATION_SECONDS", str(ACCEPTANCE_DURATION_SECONDS))
    )

    repository_root = Path(__file__).resolve().parents[2]
    default_jax_cache = _prepare_runtime_paths(output_dir, repository_root)
    jax_cache = Path(
        os.environ.get("JAX_COMPILATION_CACHE_DIR", str(default_jax_cache))
    )
    jax_cache.mkdir(parents=True, exist_ok=True)

    reporter = StatusReporter(
        report_url=report_url, report_token=report_token, task_id=task_id,
        num_timesteps=num_timesteps, interval_seconds=report_interval,
    )
    reporter.starting(
        task=task, num_timesteps=num_timesteps, num_evals=num_evals
    )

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
    captured_policy: Dict[str, Any] = {}
    try:
        import jax  # noqa: F401
        prepare_mjx_runtime()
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
        _configure_jax_cache(jax_cache)
        original_policy_params_fn = runner.policy_params_fn

        def capture_policy_params(current_step: Any, make_policy: Any, params: Any) -> Any:
            captured_policy.update(
                {"step": current_step, "make_policy": make_policy, "params": params}
            )
            return _call_policy_exporter_from_output_dir(
                original_policy_params_fn,
                output_dir,
                current_step,
                make_policy,
                params,
            )

        runner.policy_params_fn = capture_policy_params
        runner.train()
        print("[adaptive_train] training finished", flush=True)
    except Exception as e:
        return _record_failure(reporter, output_dir, e, "training")

    # ---- hard release gates; no manifest is written until every gate passes ----
    try:
        reporter.exporting_onnx()
        selected_model = _select_latest_onnx_export(output_dir)
        best, _final = artifact_manifest.publish_onnx_aliases(
            selected_model, Path(output_dir) / "onnx"
        )
        if not captured_policy:
            raise RuntimeError("training did not expose JAX policy parameters for ONNX parity")
        jax_policy = _jax_inference_policy(
            captured_policy["make_policy"], captured_policy["params"]
        )
        try:
            observation_reference = captured_policy["params"][0].mean
        except (AttributeError, IndexError, KeyError, TypeError) as error:
            raise RuntimeError(
                "training policy did not expose a frozen observation reference"
            ) from error
        observation_adapter = StructuredObservationAdapter(observation_reference)
        observation_size = int(getattr(runner, "obs_size"))
        observations = generate_normalized_observations(
            seed=int(os.environ.get("SEED", "0")),
            sample_count=int(os.environ.get("ONNX_PARITY_SAMPLE_COUNT", "256")),
            observation_size=observation_size,
        )
        parity_report = verify_onnx_parity(
            jax_policy,
            best,
            observations,
            Path(output_dir) / "metrics" / "onnx_parity.json",
            jax_observation_adapter=observation_adapter,
        )
        parity_evidence = {
            "passed": parity_report["passed"],
            "max_abs_error": parity_report["max_abs_error"],
            "sample_count": parity_report["sample_count"],
        }

        checkpoint_evidence = _run_checkpoint_acceptance(
            output_dir,
            checkpoint_path=select_latest_runner_checkpoint(output_dir),
            make_policy=captured_policy["make_policy"],
        )
        reporter.checkpoint_saved(path=checkpoint_evidence["checkpoint_path"])

        if not sim2sim_enabled:
            raise RuntimeError("Sim2Sim acceptance cannot be disabled for a success manifest")
        reporter.sim2sim_started()
        from trainer.sim2sim_eval import run_eval

        metrics = run_eval(
            onnx_path=str(best),
            output_dir=output_dir,
            task=task,
            duration_seconds=sim2sim_duration,
            backend="gpu",
        )
        sim2sim_evidence = build_acceptance_evidence(
            metrics, duration_seconds=sim2sim_duration, episodes=1
        )
        reporter.sim2sim_completed(metrics=metrics)

        manifest = artifact_manifest.build_manifest(
            output_dir=output_dir,
            verification={
                "onnx_parity": parity_evidence,
                "checkpoint_restore": {
                    "passed": checkpoint_evidence["passed"],
                    "checkpoint_path": checkpoint_evidence["checkpoint_path"],
                },
                "sim2sim": sim2sim_evidence,
            },
        )
        print(f"[adaptive_train] manifest written ({len(json.dumps(manifest))} bytes)", flush=True)
    except Exception as e:
        return _record_failure(reporter, output_dir, e, "acceptance")

    reporter.completed(metrics={"num_envs": selected_num_envs})
    print("[adaptive_train] DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
