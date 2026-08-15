import json
from pathlib import Path

import jsonschema
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from trainer.finalize_acceptance import (
    FinalizeAcceptanceError,
    _default_brax_make_policy,
    finalize_split_process_acceptance,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_default_brax_factory_reconstructs_structured_observation_policy() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    ppo_networks = pytest.importorskip("brax.training.agents.ppo.networks")
    locomotion_params = pytest.importorskip("mujoco_playground.config.locomotion_params")
    from brax.training.acme import running_statistics

    normalizer = {
        "count": {"hi": np.array(0, np.uint32), "lo": np.array(16, np.uint32)},
        "mean": {
            "state": np.zeros(101, np.float32),
            "privileged_state": np.zeros(212, np.float32),
        },
        "std": {
            "state": np.ones(101, np.float32),
            "privileged_state": np.ones(212, np.float32),
        },
        "std_eps": np.array(1e-6, np.float32),
        "summed_variance": {
            "state": np.ones(101, np.float32),
            "privileged_state": np.ones(212, np.float32),
        },
    }
    config = locomotion_params.brax_ppo_config(
        "BerkeleyHumanoidJoystickFlatTerrain"
    )
    networks = ppo_networks.make_ppo_networks(
        {"state": (101,), "privileged_state": (212,)},
        14,
        preprocess_observations_fn=running_statistics.normalize,
        **config.network_factory,
    )
    policy_params = networks.policy_network.init(jax.random.PRNGKey(1))
    value_params = networks.value_network.init(jax.random.PRNGKey(2))
    inference = _default_brax_make_policy(14)(
        [normalizer, policy_params, value_params], deterministic=True
    )

    action, _ = inference(
        {
            "state": jnp.zeros((1, 101), dtype=jnp.float32),
            "privileged_state": jnp.zeros((1, 212), dtype=jnp.float32),
        },
        jax.random.PRNGKey(3),
    )

    assert action.shape == (1, 14)
    assert action.dtype == jnp.float32
    assert bool(jnp.isfinite(action).all())


def _checkpoint_payload() -> list[dict]:
    return [
        {
            "count": {
                "hi": np.array(0, dtype=np.uint32),
                "lo": np.array(16, dtype=np.uint32),
            },
            "mean": {
                "state": np.zeros(2, dtype=np.float32),
                "privileged_state": np.zeros(3, dtype=np.float32),
            },
            "std": {
                "state": np.ones(2, dtype=np.float32),
                "privileged_state": np.ones(3, dtype=np.float32),
            },
            "std_eps": np.array(1e-6, dtype=np.float32),
            "summed_variance": {
                "state": np.ones(2, dtype=np.float32),
                "privileged_state": np.ones(3, dtype=np.float32),
            },
        },
        {
            "params": {
                "dense": {
                    "kernel": np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32),
                    "bias": np.array([0.05, -0.1], dtype=np.float32),
                }
            }
        },
        {
            "params": {
                "dense": {
                    "kernel": np.ones((3, 1), dtype=np.float32),
                    "bias": np.zeros(1, dtype=np.float32),
                }
            }
        },
    ]


def _make_policy(params, deterministic: bool):
    assert deterministic is True
    weights = np.asarray(params[1]["params"]["dense"]["kernel"])
    bias = np.asarray(params[1]["params"]["dense"]["bias"])

    def policy(observation, _key):
        return np.tanh(np.asarray(observation["state"]) @ weights + bias).astype(
            np.float32
        ), {}

    return policy


def _write_model(path: Path, weights: np.ndarray | None = None) -> None:
    weights = (
        np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32)
        if weights is None
        else weights
    )
    bias = np.array([0.05, -0.1], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["obs", "weights"], ["linear"]),
            helper.make_node("Add", ["linear", "bias"], ["biased"]),
            helper.make_node("Tanh", ["biased"], ["actions"]),
        ],
        "finalize-policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2])],
        [
            numpy_helper.from_array(weights, "weights"),
            numpy_helper.from_array(bias, "bias"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, path)


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    training = tmp_path / "training"
    (training / "onnx").mkdir(parents=True)
    _write_model(training / "onnx" / "best.onnx")
    (training / "onnx" / "final.onnx").write_bytes(
        (training / "onnx" / "best.onnx").read_bytes()
    )
    (training / "metrics").mkdir()
    (training / "metrics" / "onnx_parity.json").write_text(
        json.dumps(
            {
                "passed": True,
                "sample_count": 4,
                "max_abs_error": 1e-7,
                "mean_abs_error": 1e-8,
            }
        ),
        encoding="utf-8",
    )
    ocp = pytest.importorskip("orbax.checkpoint")
    ocp.PyTreeCheckpointer().save(
        (training / "2026_08_15_074448_22937600").resolve(),
        _checkpoint_payload(),
    )

    sim2sim = tmp_path / "isolated-sim2sim"
    result = sim2sim / "sim2sim"
    result.mkdir(parents=True)
    (result / "metrics.json").write_text(
        json.dumps(
            {
                "survival_time": 30.0,
                "step_count": 1500,
                "control_dt": 0.02,
                "rendered_frame_count": 500,
                "vx_error": 0.0,
                "vy_error": 0.0,
                "wz_error": 0.0,
                "mean_reward": 0.487,
                "nan_inf_detected": False,
            }
        ),
        encoding="utf-8",
    )
    (result / "evaluation.log").write_text("finite rollout\n", encoding="utf-8")
    (result / "evaluation.mp4").write_bytes(b"real-video-probed-at-boundary")
    return training, sim2sim


def test_supported_split_process_finalizer_revalidates_files_and_writes_manifest(
    tmp_path: Path,
) -> None:
    training, sim2sim = _inputs(tmp_path)
    output = tmp_path / "finalized"

    manifest = finalize_split_process_acceptance(
        training_output=training,
        sim2sim_output=sim2sim,
        output_dir=output,
        make_policy=_make_policy,
        video_probe=lambda _path: 500,
    )

    schema = json.loads(
        (REPOSITORY_ROOT / "contracts" / "artifact-manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(manifest, schema)
    paths = {artifact["path"] for artifact in manifest["artifacts"]}
    assert {
        "metrics/checkpoint_warm_start.json",
        "metrics/process_topology.json",
        "metrics/onnx_parity.json",
        "sim2sim/metrics.json",
        "sim2sim/evaluation.mp4",
    } <= paths
    topology = json.loads(
        (output / "metrics" / "process_topology.json").read_text(encoding="utf-8")
    )
    capability = json.loads(
        (output / "metrics" / "checkpoint_warm_start.json").read_text(
            encoding="utf-8"
        )
    )
    assert topology["process_topology"] == "split_process"
    assert topology["sim2sim_step_count"] == 1500
    assert topology["sim2sim_frame_count"] == 500
    assert capability["mode"] == "policy_warm_start"
    assert capability["full_training_resume"] is False
    assert manifest == json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert not (output / "failure.json").exists()


def test_split_process_finalizer_recomputes_parity_and_rejects_forged_pass_json(
    tmp_path: Path,
) -> None:
    training, sim2sim = _inputs(tmp_path)
    mismatched = np.array([[2.0, -1.0], [-0.25, 0.75]], dtype=np.float32)
    _write_model(training / "onnx" / "best.onnx", mismatched)
    (training / "onnx" / "final.onnx").write_bytes(
        (training / "onnx" / "best.onnx").read_bytes()
    )
    output = tmp_path / "rejected"

    with pytest.raises(FinalizeAcceptanceError, match="parity"):
        finalize_split_process_acceptance(
            training_output=training,
            sim2sim_output=sim2sim,
            output_dir=output,
            make_policy=_make_policy,
            video_probe=lambda _path: 500,
        )

    assert not (output / "manifest.json").exists()
    assert (output / "failure.json").is_file()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda metrics: metrics.pop("step_count"), "step_count"),
        (lambda metrics: metrics.update(step_count=1499), "step_count"),
        (lambda metrics: metrics.update(control_dt=0.025), "control_dt"),
        (
            lambda metrics: metrics.update(rendered_frame_count=499),
            "rendered_frame_count",
        ),
        (lambda metrics: metrics.pop("vx_error"), "vx_error"),
    ],
)
def test_split_process_finalizer_rejects_missing_or_forged_rollout_observations(
    tmp_path: Path, mutation, message: str
) -> None:
    training, sim2sim = _inputs(tmp_path)
    metrics_path = sim2sim / "sim2sim" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    mutation(metrics)
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    output = tmp_path / "rejected"

    with pytest.raises(FinalizeAcceptanceError, match=message):
        finalize_split_process_acceptance(
            training_output=training,
            sim2sim_output=sim2sim,
            output_dir=output,
            make_policy=_make_policy,
            video_probe=lambda _path: 500,
        )

    assert not (output / "manifest.json").exists()
    assert (output / "failure.json").is_file()


def test_split_process_finalizer_rejects_video_count_that_disagrees_with_metrics(
    tmp_path: Path,
) -> None:
    training, sim2sim = _inputs(tmp_path)
    output = tmp_path / "rejected"

    with pytest.raises(FinalizeAcceptanceError, match="frame"):
        finalize_split_process_acceptance(
            training_output=training,
            sim2sim_output=sim2sim,
            output_dir=output,
            make_policy=_make_policy,
            video_probe=lambda _path: 499,
        )

    assert not (output / "manifest.json").exists()
    assert (output / "failure.json").is_file()
