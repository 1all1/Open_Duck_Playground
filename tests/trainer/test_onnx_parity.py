import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from trainer import onnx_parity
from trainer.adaptive_train import _jax_inference_policy
from trainer.onnx_parity import (
    MAX_ABS_ERROR,
    MEAN_ABS_ERROR,
    OnnxParityError,
    generate_normalized_observations,
    verify_onnx_parity,
)


def _write_linear_tanh_model(
    path: Path,
    weights: np.ndarray,
    bias: np.ndarray,
    *,
    apply_tanh: bool = True,
    batch_size: int | None = None,
) -> None:
    nodes = [
        helper.make_node("MatMul", ["obs", "weights"], ["linear"]),
        helper.make_node("Add", ["linear", "bias"], ["biased"]),
    ]
    output_name = "biased"
    if apply_tanh:
        nodes.append(helper.make_node("Tanh", ["biased"], ["actions"]))
        output_name = "actions"
    graph = helper.make_graph(
        nodes,
        "parity-policy",
        [
            helper.make_tensor_value_info(
                "obs", TensorProto.FLOAT, [batch_size, weights.shape[0]]
            )
        ],
        [
            helper.make_tensor_value_info(
                output_name, TensorProto.FLOAT, [batch_size, weights.shape[1]]
            )
        ],
        [numpy_helper.from_array(weights, "weights"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.save(model, path)


def test_fixed_seed_observations_are_finite_normalized_and_repeatable() -> None:
    first = generate_normalized_observations(seed=17, sample_count=32, observation_size=5)
    second = generate_normalized_observations(seed=17, sample_count=32, observation_size=5)

    np.testing.assert_array_equal(first, second)
    assert first.shape == (32, 5)
    assert first.dtype == np.float32
    assert np.isfinite(first).all()
    assert abs(float(first.mean())) < 1e-6
    assert abs(float(first.std()) - 1.0) < 1e-6


def test_real_jax_and_onnxruntime_outputs_pass_fixed_parity_thresholds(tmp_path: Path) -> None:
    weights = np.array([[0.25, -0.5], [0.75, 0.125], [-0.2, 0.4]], dtype=np.float32)
    bias = np.array([0.05, -0.1], dtype=np.float32)
    model_path = tmp_path / "policy.onnx"
    report_path = tmp_path / "onnx_parity.json"
    _write_linear_tanh_model(model_path, weights, bias)

    observations = generate_normalized_observations(
        seed=2026, sample_count=64, observation_size=3
    )
    report = verify_onnx_parity(
        lambda obs: jnp.tanh(obs @ jnp.asarray(weights) + jnp.asarray(bias)),
        model_path,
        observations,
        report_path,
    )

    assert report["passed"] is True
    assert report["sample_count"] == 64
    assert report["jax_shape"] == [64, 2]
    assert report["onnx_shape"] == [64, 2]
    assert report["jax_dtype"] == report["onnx_dtype"] == "float32"
    assert report["max_abs_error"] <= MAX_ABS_ERROR == 1e-4
    assert report["mean_abs_error"] <= MEAN_ABS_ERROR == 1e-5
    assert json.loads(report_path.read_text(encoding="utf-8")) == report


def test_flat_batch_is_rebuilt_from_frozen_policy_observation_layout(
    tmp_path: Path,
) -> None:
    weights = np.array([[0.25, -0.5], [0.75, 0.125], [-0.2, 0.4]], dtype=np.float32)
    bias = np.array([0.05, -0.1], dtype=np.float32)
    model_path = tmp_path / "policy.onnx"
    _write_linear_tanh_model(model_path, weights, bias)
    flat = generate_normalized_observations(
        seed=2026, sample_count=8, observation_size=3
    )
    frozen_reference = {
        "state": np.zeros(3, dtype=np.float32),
        "privileged_state": np.arange(7, dtype=np.float32),
    }
    normalizer = SimpleNamespace(mean=frozen_reference)

    def make_policy(params, deterministic):
        assert deterministic is True

        def policy(observations, key):
            del key
            if isinstance(observations, Mapping):
                state = observations["state"]
                mean = params.mean["state"]
            else:
                state = observations
                mean = params.mean
            normalized = state - mean
            return jnp.tanh(normalized @ jnp.asarray(weights) + jnp.asarray(bias)), {}

        return policy

    jax_policy = _jax_inference_policy(make_policy, normalizer)
    with pytest.raises(TypeError, match="missing.*key"):
        jax_policy(flat)

    adapter = onnx_parity.StructuredObservationAdapter(frozen_reference)
    report = verify_onnx_parity(
        jax_policy,
        model_path,
        flat,
        tmp_path / "onnx_parity.json",
        jax_observation_adapter=adapter,
    )

    assert report["passed"] is True
    assert report["jax_observation_layout"] == [
        {"field": "state", "shape": [3], "dtype": "float32", "policy_input": True},
        {
            "field": "privileged_state",
            "shape": [7],
            "dtype": "float32",
            "policy_input": False,
        },
    ]


@pytest.mark.parametrize(
    ("reference", "flat", "message"),
    [
        (
            {
                "state": np.zeros(3, dtype=np.float32),
                "unexpected": np.zeros(2, dtype=np.float32),
            },
            np.zeros((2, 3), dtype=np.float32),
            "fields",
        ),
        (
            {
                "state": np.zeros(3, dtype=np.float32),
                "privileged_state": np.zeros(7, dtype=np.float32),
            },
            np.zeros((2, 4), dtype=np.float32),
            "length",
        ),
        (
            {
                "state": np.zeros(3, dtype=np.float64),
                "privileged_state": np.zeros(7, dtype=np.float32),
            },
            np.zeros((2, 3), dtype=np.float32),
            "dtype",
        ),
    ],
)
def test_structured_observation_adapter_fails_closed_on_unknown_or_wrong_layout(
    reference: dict[str, np.ndarray], flat: np.ndarray, message: str
) -> None:
    with pytest.raises(OnnxParityError, match=message):
        adapter = onnx_parity.StructuredObservationAdapter(reference)
        adapter(flat)


def test_fixed_batch_one_model_runs_frozen_samples_in_order_one_at_a_time(
    tmp_path: Path,
) -> None:
    import onnxruntime as ort

    weights = np.array([[0.5, -0.25], [0.125, 0.75]], dtype=np.float32)
    bias = np.array([0.1, -0.2], dtype=np.float32)
    model_path = tmp_path / "fixed-batch-policy.onnx"
    _write_linear_tanh_model(
        model_path, weights, bias, batch_size=1
    )
    flat = generate_normalized_observations(
        seed=73, sample_count=4, observation_size=2
    )
    frozen_reference = {
        "state": np.zeros(2, dtype=np.float32),
        "privileged_state": np.arange(5, dtype=np.float32),
    }
    adapter = onnx_parity.StructuredObservationAdapter(frozen_reference)
    seen: list[np.ndarray] = []

    def policy(observations):
        state = np.asarray(observations["state"])
        seen.append(state.copy())
        return jnp.tanh(state @ jnp.asarray(weights) + jnp.asarray(bias))

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    with pytest.raises(Exception, match="Got: 4 Expected: 1"):
        session.run(None, {"obs": flat})

    report = verify_onnx_parity(
        policy,
        model_path,
        flat,
        tmp_path / "fixed_batch_parity.json",
        jax_observation_adapter=adapter,
    )

    assert report["passed"] is True
    assert report["sample_count"] == 4
    assert report["jax_shape"] == report["onnx_shape"] == [4, 2]
    assert report["jax_dtype"] == report["onnx_dtype"] == "float32"
    assert len(seen) == 4
    assert all(sample.shape == (1, 2) for sample in seen)
    np.testing.assert_array_equal(np.concatenate(seen, axis=0), flat)


def test_per_sample_parity_error_identifies_the_failing_sample(tmp_path: Path) -> None:
    weights = np.eye(1, dtype=np.float32)
    model_path = tmp_path / "fixed-batch-policy.onnx"
    _write_linear_tanh_model(
        model_path, weights, np.zeros(1, dtype=np.float32), batch_size=1
    )
    flat = np.array([[0.0], [1.0], [2.0]], dtype=np.float32)

    def policy(sample):
        return jnp.where(sample == 1.0, jnp.nan, jnp.tanh(sample))

    with pytest.raises(OnnxParityError, match="sample 1.*non-finite"):
        verify_onnx_parity(
            policy,
            model_path,
            flat,
            tmp_path / "failed_sample_parity.json",
        )

    failed = json.loads(
        (tmp_path / "failed_sample_parity.json").read_text(encoding="utf-8")
    )
    assert failed["failed_sample_index"] == 1


def test_empty_parity_batch_is_rejected(tmp_path: Path) -> None:
    weights = np.eye(1, dtype=np.float32)
    model_path = tmp_path / "fixed-batch-policy.onnx"
    _write_linear_tanh_model(
        model_path, weights, np.zeros(1, dtype=np.float32), batch_size=1
    )

    with pytest.raises(OnnxParityError, match="empty"):
        verify_onnx_parity(
            lambda sample: sample,
            model_path,
            np.empty((0, 1), dtype=np.float32),
            tmp_path / "empty_parity.json",
        )


@pytest.mark.parametrize("bad_side", ["jax", "onnx"])
def test_nan_or_inf_fails_immediately_and_records_failed_report(
    tmp_path: Path, bad_side: str
) -> None:
    weights = np.eye(2, dtype=np.float32)
    bias = np.zeros(2, dtype=np.float32)
    if bad_side == "onnx":
        bias[0] = np.inf
    model_path = tmp_path / "policy.onnx"
    report_path = tmp_path / "onnx_parity.json"
    _write_linear_tanh_model(model_path, weights, bias, apply_tanh=bad_side != "onnx")
    policy = (
        (lambda obs: jnp.full((obs.shape[0], 2), jnp.nan, dtype=jnp.float32))
        if bad_side == "jax"
        else (lambda obs: obs)
    )

    with pytest.raises(OnnxParityError, match="non-finite"):
        verify_onnx_parity(
            policy,
            model_path,
            np.ones((4, 2), dtype=np.float32),
            report_path,
        )

    failed = json.loads(report_path.read_text(encoding="utf-8"))
    assert failed["passed"] is False
    assert failed["sample_count"] == 4


def test_shape_or_dtype_mismatch_fails_before_error_statistics(tmp_path: Path) -> None:
    weights = np.eye(2, dtype=np.float32)
    model_path = tmp_path / "policy.onnx"
    _write_linear_tanh_model(model_path, weights, np.zeros(2, dtype=np.float32))

    with pytest.raises(OnnxParityError, match="shape mismatch"):
        verify_onnx_parity(
            lambda obs: obs[:, :1],
            model_path,
            np.ones((3, 2), dtype=np.float32),
            tmp_path / "onnx_parity.json",
        )
