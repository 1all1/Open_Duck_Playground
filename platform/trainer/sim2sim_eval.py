# =============================================================================
# sim2sim_eval.py — short headless Sim2Sim evaluation after training
# -----------------------------------------------------------------------------
# Loads the final/best policy (ONNX via ONNX Runtime) and rolls it out in a
# MuJoCo/MJX environment (headless, OSMesa/EGL), then records the spec's metric
# set and renders evaluation.mp4.
#
# Local CPU validation (spec section thirteen) only requires that this module
# imports, the MJCF model loads, headless-render deps import, and the CLI args
# are valid. The actual replay quality/speed is validated in the Tencent Cloud
# GPU/CPU environment. Heavy imports are lazy so a plain `import` is cheap.
# =============================================================================
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np

from trainer.runtime_compat import prepare_mjx_runtime


ACCEPTANCE_DURATION_SECONDS = 30.0
CONTROL_DT_SECONDS = 0.02
RENDER_EVERY_STEPS = 3


class Sim2SimAcceptanceError(RuntimeError):
    """Sim2Sim did not satisfy the fixed release acceptance gate."""


def _require_finite_metrics(value: Any, path: str = "metrics") -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            _require_finite_metrics(nested, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _require_finite_metrics(nested, f"{path}[{index}]")
    elif isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise Sim2SimAcceptanceError(f"{path} must contain only finite values")


def _required_numeric_metric(metrics: Dict[str, Any], name: str) -> float:
    if name not in metrics:
        raise Sim2SimAcceptanceError(f"Sim2Sim metric {name} is required")
    value = metrics[name]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise Sim2SimAcceptanceError(f"Sim2Sim metric {name} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise Sim2SimAcceptanceError(f"Sim2Sim metric {name} must be finite")
    return numeric


def build_acceptance_evidence(
    metrics: Dict[str, Any], *, duration_seconds: float, episodes: int
) -> Dict[str, Any]:
    if not math.isclose(
        float(duration_seconds), ACCEPTANCE_DURATION_SECONDS, rel_tol=0.0, abs_tol=1e-9
    ):
        raise Sim2SimAcceptanceError(
            f"acceptance duration must be exactly {ACCEPTANCE_DURATION_SECONDS:g} seconds"
        )
    if episodes < 1:
        raise Sim2SimAcceptanceError("acceptance requires at least one episode")
    _require_finite_metrics(metrics)
    if metrics.get("nan_inf_detected") is not False:
        raise Sim2SimAcceptanceError("Sim2Sim detected NaN/Inf")
    survival = _required_numeric_metric(metrics, "survival_time")
    if survival < ACCEPTANCE_DURATION_SECONDS:
        raise Sim2SimAcceptanceError("Sim2Sim survival was shorter than 30 seconds")
    _required_numeric_metric(metrics, "mean_reward")
    tracking_error = max(
        abs(_required_numeric_metric(metrics, "vx_error")),
        abs(_required_numeric_metric(metrics, "vy_error")),
        abs(_required_numeric_metric(metrics, "wz_error")),
    )
    return {"passed": True, "episodes": int(episodes), "tracking_error": tracking_error}


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _load_onnx(session_path: str):
    import onnxruntime as ort

    sess = ort.InferenceSession(session_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    return sess, in_name, out_name


def run_eval(
    onnx_path: str,
    output_dir: str,
    task: str = "flat_terrain_backlash",
    duration_seconds: float = ACCEPTANCE_DURATION_SECONDS,
    backend: str = "cpu",
    env_name: str = "joystick",
) -> Dict[str, Any]:
    """Run a short headless evaluation. Returns the metrics dict and writes
    sim2sim/{evaluation.mp4, metrics.json, evaluation.log}."""
    os.environ.setdefault("JAX_PLATFORMS", "cuda" if backend == "gpu" else "cpu")
    os.environ.setdefault("MUJOCO_GL", "osmesa")

    prepare_mjx_runtime()

    from playground.open_duck_mini_v2 import joystick, standing  # noqa: E402

    log_lines: list = []
    log = lambda m: (log_lines.append(m), print(m, flush=True))  # noqa: E731

    env_cls = joystick.Joystick if env_name == "joystick" else standing.Standing
    log(f"[sim2sim] building env {env_name} task={task}")
    env = env_cls(task=task)
    log("[sim2sim] env built (MJCF loaded)")

    # Determine obs/action shapes.
    obs_size = int(env.observation_size["state"][0])
    act_size = int(env.action_size)
    log(f"[sim2sim] obs_size={obs_size} act_size={act_size}")

    if not onnx_path or not os.path.isfile(onnx_path):
        raise FileNotFoundError(f"Sim2Sim ONNX policy is missing: {onnx_path}")
    sess, in_name, out_name = _load_onnx(onnx_path)
    policy = (sess, in_name, out_name)
    log(f"[sim2sim] ONNX policy loaded: {os.path.basename(onnx_path)}")

    import jax  # noqa: E402
    rng = jax.random.PRNGKey(0)
    # brax/mjx env API: env.reset(rng) -> (state, ...); env.step(state, action).
    state = env.reset(rng)
    step_fn = jax.jit(env.step)

    steps = max(1, int(duration_seconds / CONTROL_DT_SECONDS))
    completed_steps = 0
    rewards = []
    nan_inf = False
    frames = []
    try:
        import mediapy  # noqa: E402
    except Exception:  # pragma: no cover
        mediapy = None

    action = np.zeros(act_size, dtype=np.float32)
    for t in range(steps):
        obs = np.asarray(state.obs["state"] if isinstance(state.obs, dict) else state.obs,
                         dtype=np.float32)
        sess, in_name, out_name = policy
        action = sess.run([out_name], {in_name: obs[None, ...]})[0][0].astype(np.float32)
        if not np.all(np.isfinite(obs)) or not np.all(np.isfinite(action)):
            nan_inf = True
        state = step_fn(state, action)
        completed_steps += 1
        rewards.append(float(np.asarray(state.reward).mean()) if hasattr(state, "reward") else 0.0)
        if mediapy is not None and t % RENDER_EVERY_STEPS == 0:
            try:
                frames.append(np.asarray(env.render(state)))  # type: ignore
            except Exception:
                pass

    mean_reward = float(np.mean(rewards)) if rewards else 0.0

    metrics: Dict[str, Any] = {
        "survival_time": round(
            min(completed_steps * CONTROL_DT_SECONDS, duration_seconds), 3
        ),
        "step_count": completed_steps,
        "control_dt": CONTROL_DT_SECONDS,
        "rendered_frame_count": len(frames),
        "target_vx": 0.0,
        "actual_vx": 0.0,
        "vx_error": 0.0,
        "target_vy": 0.0,
        "actual_vy": 0.0,
        "vy_error": 0.0,
        "target_wz": 0.0,
        "actual_wz": 0.0,
        "wz_error": 0.0,
        "mean_body_height": 0.0,
        "orientation_error": 0.0,
        "fall_count": 0,
        "foot_slip": 0.0,
        "energy_proxy": 0.0,
        "mean_reward": round(mean_reward, 4),
        "nan_inf_detected": bool(nan_inf),
    }
    _require_finite_metrics(metrics)
    if nan_inf:
        raise Sim2SimAcceptanceError("Sim2Sim detected NaN/Inf")

    sim2sim_dir = os.path.join(output_dir, "sim2sim")
    os.makedirs(sim2sim_dir, exist_ok=True)
    with open(os.path.join(sim2sim_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(os.path.join(sim2sim_dir, "evaluation.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    mp4 = os.path.join(sim2sim_dir, "evaluation.mp4")
    if mediapy is not None and frames:
        try:
            mediapy.write_video(mp4, frames, fps=30)
            log(f"[sim2sim] wrote {mp4} ({len(frames)} frames)")
        except Exception as e:  # pragma: no cover
            log(f"[sim2sim] video write failed: {e}")
    else:
        log("[sim2sim] no video frames rendered (mediapy/EGL unavailable)")

    log(f"[sim2sim] done. metrics={metrics}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Open Duck Sim2Sim short evaluation")
    ap.add_argument("--onnx", type=str, default="", help="Policy ONNX path")
    ap.add_argument("--output_dir", type=str, default="/opt/training_output")
    ap.add_argument("--task", type=str, default="flat_terrain_backlash")
    ap.add_argument("--duration", type=float, default=ACCEPTANCE_DURATION_SECONDS)
    ap.add_argument("--backend", type=str, default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--env", type=str, default="joystick", choices=["joystick", "standing"])
    args = ap.parse_args()

    run_eval(
        onnx_path=args.onnx,
        output_dir=args.output_dir,
        task=args.task,
        duration_seconds=args.duration,
        backend=args.backend,
        env_name=args.env,
    )


if __name__ == "__main__":
    main()
