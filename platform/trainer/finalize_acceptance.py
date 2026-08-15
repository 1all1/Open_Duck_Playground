"""Finalize a supported split-process training acceptance from real artifacts."""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from trainer import artifact_manifest
from trainer.checkpoint_verify import (
    PolicyWarmStartError,
    select_latest_runner_checkpoint,
    verify_policy_warm_start,
)
from trainer.onnx_parity import (
    MAX_ABS_ERROR,
    MEAN_ABS_ERROR,
    StructuredObservationAdapter,
    generate_normalized_observations,
    verify_onnx_parity,
)
from trainer.sim2sim_eval import (
    ACCEPTANCE_DURATION_SECONDS,
    CONTROL_DT_SECONDS,
    build_acceptance_evidence,
)


REQUIRED_MANIFEST_ARTIFACTS = (
    "metrics/checkpoint_warm_start.json",
    "metrics/process_topology.json",
)
EXPECTED_SIM2SIM_STEPS = 1500
EXPECTED_SIM2SIM_FRAMES = 500


class FinalizeAcceptanceError(RuntimeError):
    """Raw split-process artifacts did not satisfy the production release gate."""


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FinalizeAcceptanceError(f"{label} is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise FinalizeAcceptanceError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise FinalizeAcceptanceError(f"{label} must be a JSON object")
    return payload


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _copy_exact(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FinalizeAcceptanceError(f"required artifact is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if artifact_manifest.sha256_file(source) != artifact_manifest.sha256_file(destination):
        raise FinalizeAcceptanceError(f"copied artifact digest mismatch: {source.name}")


def _validate_source_parity(path: Path) -> int:
    evidence = _read_json(path, "source ONNX parity evidence")
    if evidence.get("passed") is not True:
        raise FinalizeAcceptanceError("source ONNX parity evidence did not pass")
    sample_count = evidence.get("sample_count")
    maximum = evidence.get("max_abs_error")
    mean = evidence.get("mean_abs_error")
    if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 1:
        raise FinalizeAcceptanceError("source parity sample_count must be positive")
    if not isinstance(maximum, (int, float)) or not math.isfinite(float(maximum)):
        raise FinalizeAcceptanceError("source parity max_abs_error must be finite")
    if not isinstance(mean, (int, float)) or not math.isfinite(float(mean)):
        raise FinalizeAcceptanceError("source parity mean_abs_error must be finite")
    if float(maximum) > MAX_ABS_ERROR or float(mean) > MEAN_ABS_ERROR:
        raise FinalizeAcceptanceError("source parity thresholds were exceeded")
    return sample_count


def _onnx_contract(model_path: Path) -> tuple[int, int]:
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        model_input = session.get_inputs()[0]
        model_output = session.get_outputs()[0]
    except Exception as error:
        raise FinalizeAcceptanceError(f"ONNX Runtime could not load best.onnx: {error}") from error
    if model_input.type != "tensor(float)" or model_output.type != "tensor(float)":
        raise FinalizeAcceptanceError("ONNX input and output dtypes must be float32")
    input_shape = model_input.shape
    output_shape = model_output.shape
    if (
        len(input_shape) != 2
        or len(output_shape) != 2
        or input_shape[0] != 1
        or output_shape[0] != 1
        or not isinstance(input_shape[1], int)
        or not isinstance(output_shape[1], int)
    ):
        raise FinalizeAcceptanceError("ONNX input/output must have fixed batch-one shapes")
    return int(input_shape[1]), int(output_shape[1])


def _default_brax_make_policy(action_size: int) -> Callable[..., Any]:
    def make_policy(params: Any, deterministic: bool = True) -> Any:
        from brax.training.acme import running_statistics
        from brax.training.agents.ppo import networks as ppo_networks
        from brax.training import types as training_types
        from mujoco_playground.config import locomotion_params
        normalizer = params[0]
        observation_size = {
            field: tuple(np.asarray(value).shape)
            for field, value in normalizer["mean"].items()
        }
        config = locomotion_params.brax_ppo_config(
            "BerkeleyHumanoidJoystickFlatTerrain"
        )
        network_factory = functools.partial(
            ppo_networks.make_ppo_networks, **config.network_factory
        )
        networks = network_factory(
            observation_size,
            action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        normalizer_state = running_statistics.RunningStatisticsState(
            mean=normalizer["mean"],
            std=normalizer["std"],
            count=training_types.UInt64(**normalizer["count"]),
            summed_variance=normalizer["summed_variance"],
            std_eps=normalizer["std_eps"],
        )
        return ppo_networks.make_inference_fn(networks)(
            (normalizer_state, params[1], params[2]), deterministic=deterministic
        )

    return make_policy


def _jax_policy(make_policy: Callable[..., Any], params: Any) -> Callable[[Any], Any]:
    import jax

    inference = make_policy(params, deterministic=True)

    def policy(observation: Any) -> Any:
        result = inference(observation, jax.random.PRNGKey(0))
        return result[0] if isinstance(result, tuple) else result

    return policy


def _restore_payload(checkpoint: Path) -> Any:
    try:
        from orbax import checkpoint as ocp

        return ocp.PyTreeCheckpointer().restore(checkpoint.resolve())
    except Exception as error:
        raise FinalizeAcceptanceError(f"real Orbax checkpoint restore failed: {error}") from error


def _probe_video_frames(path: Path) -> int:
    try:
        import mediapy

        frames = mediapy.read_video(str(path))
    except Exception as error:
        raise FinalizeAcceptanceError(f"evaluation.mp4 could not be decoded: {error}") from error
    if frames.ndim != 4:
        raise FinalizeAcceptanceError("evaluation.mp4 did not decode to RGB video frames")
    return int(frames.shape[0])


def _validate_sim2sim_execution(metrics: dict[str, Any]) -> tuple[int, float, int]:
    for name in ("step_count", "control_dt", "rendered_frame_count"):
        if name not in metrics:
            raise FinalizeAcceptanceError(f"Sim2Sim metric {name} is required")
    step_count = metrics["step_count"]
    rendered_frame_count = metrics["rendered_frame_count"]
    control_dt = metrics["control_dt"]
    if isinstance(step_count, bool) or not isinstance(step_count, int):
        raise FinalizeAcceptanceError("Sim2Sim step_count must be an integer")
    if isinstance(rendered_frame_count, bool) or not isinstance(
        rendered_frame_count, int
    ):
        raise FinalizeAcceptanceError(
            "Sim2Sim rendered_frame_count must be an integer"
        )
    if isinstance(control_dt, bool) or not isinstance(
        control_dt, (int, float, np.number)
    ):
        raise FinalizeAcceptanceError("Sim2Sim control_dt must be numeric")
    control_dt_value = float(control_dt)
    if not math.isfinite(control_dt_value) or not math.isclose(
        control_dt_value, CONTROL_DT_SECONDS, rel_tol=0.0, abs_tol=1e-12
    ):
        raise FinalizeAcceptanceError(
            f"Sim2Sim control_dt must be {CONTROL_DT_SECONDS:g}"
        )
    if step_count != EXPECTED_SIM2SIM_STEPS:
        raise FinalizeAcceptanceError(
            f"Sim2Sim step_count {step_count} != {EXPECTED_SIM2SIM_STEPS}"
        )
    if rendered_frame_count != EXPECTED_SIM2SIM_FRAMES:
        raise FinalizeAcceptanceError(
            "Sim2Sim rendered_frame_count "
            f"{rendered_frame_count} != {EXPECTED_SIM2SIM_FRAMES}"
        )
    observed_duration = step_count * control_dt_value
    if not math.isclose(
        observed_duration,
        ACCEPTANCE_DURATION_SECONDS,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise FinalizeAcceptanceError(
            "Sim2Sim observed step_count * control_dt did not equal 30 seconds"
        )
    return step_count, control_dt_value, rendered_frame_count


def _checkpoint_tree_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    files = sorted(candidate for candidate in path.rglob("*") if candidate.is_file())
    if not files:
        raise FinalizeAcceptanceError("runner checkpoint directory is empty")
    for artifact in files:
        relative = artifact.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(artifact_manifest.sha256_file(artifact)))
    return digest.hexdigest()


def finalize_split_process_acceptance(
    *,
    training_output: str | Path,
    sim2sim_output: str | Path,
    output_dir: str | Path,
    make_policy: Callable[..., Any] | None = None,
    video_probe: Callable[[Path], int] | None = None,
) -> dict[str, Any]:
    training = Path(training_output).resolve()
    sim2sim_source = Path(sim2sim_output).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    try:
        if len({training, sim2sim_source, output}) != 3:
            raise FinalizeAcceptanceError(
                "training, Sim2Sim, and finalized output directories must be distinct"
            )
        if not training.is_dir() or not sim2sim_source.is_dir():
            raise FinalizeAcceptanceError("training and Sim2Sim source directories must exist")
        if (training / "failure.json").exists() or (sim2sim_source / "failure.json").exists():
            raise FinalizeAcceptanceError("source evidence contains failure.json")

        best_source = training / "onnx" / "best.onnx"
        final_source = training / "onnx" / "final.onnx"
        if not best_source.is_file() or not final_source.is_file():
            raise FinalizeAcceptanceError("best.onnx and final.onnx are required")
        best_sha = artifact_manifest.sha256_file(best_source)
        final_sha = artifact_manifest.sha256_file(final_source)
        if best_sha != final_sha:
            raise FinalizeAcceptanceError("best.onnx and final.onnx SHA-256 must match")
        observation_size, action_size = _onnx_contract(best_source)
        sample_count = _validate_source_parity(training / "metrics" / "onnx_parity.json")

        best = output / "onnx" / "best.onnx"
        final = output / "onnx" / "final.onnx"
        _copy_exact(best_source, best)
        _copy_exact(final_source, final)

        try:
            source_checkpoint = select_latest_runner_checkpoint(training)
        except PolicyWarmStartError as error:
            raise FinalizeAcceptanceError(str(error)) from error
        checkpoint = output / "checkpoints" / source_checkpoint.name
        shutil.copytree(source_checkpoint, checkpoint)
        if _checkpoint_tree_sha256(source_checkpoint) != _checkpoint_tree_sha256(checkpoint):
            raise FinalizeAcceptanceError("copied runner checkpoint tree digest mismatch")

        policy_factory = make_policy or _default_brax_make_policy(action_size)
        checkpoint_evidence = verify_policy_warm_start(
            checkpoint,
            make_policy=policy_factory,
            report_path=output / "metrics" / "checkpoint_warm_start.json",
            checkpoint_path_for_manifest=checkpoint.relative_to(output).as_posix(),
        )
        params = _restore_payload(checkpoint)
        adapter = StructuredObservationAdapter(params[0]["mean"])
        observations = generate_normalized_observations(
            seed=0,
            sample_count=sample_count,
            observation_size=observation_size,
        )
        try:
            parity = verify_onnx_parity(
                _jax_policy(policy_factory, params),
                best,
                observations,
                output / "metrics" / "onnx_parity.json",
                jax_observation_adapter=adapter,
            )
        except Exception as error:
            raise FinalizeAcceptanceError(f"recomputed ONNX parity failed: {error}") from error

        sim2sim_result = sim2sim_source / "sim2sim"
        metrics_source = sim2sim_result / "metrics.json"
        video_source = sim2sim_result / "evaluation.mp4"
        log_source = sim2sim_result / "evaluation.log"
        metrics = _read_json(metrics_source, "Sim2Sim metrics")
        step_count, control_dt, rendered_frame_count = _validate_sim2sim_execution(
            metrics
        )
        sim2sim_evidence = build_acceptance_evidence(
            metrics, duration_seconds=ACCEPTANCE_DURATION_SECONDS, episodes=1
        )
        frame_count = int((video_probe or _probe_video_frames)(video_source))
        if frame_count != rendered_frame_count:
            raise FinalizeAcceptanceError(
                "evaluation.mp4 frame count "
                f"{frame_count} != metrics rendered_frame_count {rendered_frame_count}"
            )
        for source in (metrics_source, video_source, log_source):
            _copy_exact(source, output / "sim2sim" / source.name)
        _write_json_atomic(output / "metrics" / "sim2sim_acceptance.json", sim2sim_evidence)

        topology = {
            "schema": "open-duck-process-topology/v1",
            "process_topology": "split_process",
            "training_onnx_sha256": best_sha,
            "source_parity_sha256": artifact_manifest.sha256_file(
                training / "metrics" / "onnx_parity.json"
            ),
            "checkpoint_tree_sha256": _checkpoint_tree_sha256(checkpoint),
            "checkpoint_capability": {
                "mode": checkpoint_evidence["mode"],
                "full_training_resume": checkpoint_evidence["full_training_resume"],
                "evidence_path": "metrics/checkpoint_warm_start.json",
            },
            "sim2sim_metrics_sha256": artifact_manifest.sha256_file(
                output / "sim2sim" / "metrics.json"
            ),
            "sim2sim_video_sha256": artifact_manifest.sha256_file(
                output / "sim2sim" / "evaluation.mp4"
            ),
            "sim2sim_step_count": step_count,
            "sim2sim_control_dt": control_dt,
            "sim2sim_frame_count": frame_count,
        }
        _write_json_atomic(output / "metrics" / "process_topology.json", topology)

        manifest = artifact_manifest.build_manifest(
            output,
            verification={
                "onnx_parity": {
                    "passed": parity["passed"],
                    "max_abs_error": parity["max_abs_error"],
                    "sample_count": parity["sample_count"],
                },
                "checkpoint_restore": {
                    "passed": checkpoint_evidence["passed"],
                    "checkpoint_path": checkpoint_evidence["checkpoint_path"],
                },
                "sim2sim": sim2sim_evidence,
            },
            required_artifact_paths=REQUIRED_MANIFEST_ARTIFACTS,
        )
        failure_path = output / "failure.json"
        if failure_path.exists():
            failure_path.unlink()
        return manifest
    except Exception as error:
        artifact_manifest.write_failure(
            output,
            str(error),
            {"phase": "split_process_finalize", "process_topology": "split_process"},
        )
        if isinstance(error, FinalizeAcceptanceError):
            raise
        raise FinalizeAcceptanceError(str(error)) from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-output", required=True)
    parser.add_argument("--sim2sim-output", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        manifest = finalize_split_process_acceptance(
            training_output=args.training_output,
            sim2sim_output=args.sim2sim_output,
            output_dir=args.output_dir,
        )
    except FinalizeAcceptanceError as error:
        print(f"[finalize_acceptance] FAILED: {error}", file=sys.stderr, flush=True)
        return 1
    print(
        f"[finalize_acceptance] PASS: {len(manifest['artifacts'])} artifacts",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
