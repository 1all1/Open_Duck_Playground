"""Numerical acceptance gate between a JAX policy and its ONNX export."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np


MAX_ABS_ERROR = 1e-4
MEAN_ABS_ERROR = 1e-5


class OnnxParityError(RuntimeError):
    """Raised after a failed parity report has been persisted."""


class StructuredObservationAdapter:
    """Rebuild the fixed Open Duck observation pytree around a flat policy batch."""

    FIELD_ORDER = ("state", "privileged_state")
    POLICY_INPUT_FIELD = "state"

    def __init__(self, reference_observation: Mapping[str, Any]) -> None:
        if not isinstance(reference_observation, Mapping):
            raise OnnxParityError("observation reference must be a mapping")
        actual_fields = set(reference_observation)
        expected_fields = set(self.FIELD_ORDER)
        if actual_fields != expected_fields:
            raise OnnxParityError(
                "observation reference fields must be exactly "
                f"{self.FIELD_ORDER}; got {tuple(reference_observation)}"
            )

        self._reference: dict[str, np.ndarray] = {}
        self.audit: list[dict[str, Any]] = []
        for field in self.FIELD_ORDER:
            value = np.asarray(reference_observation[field])
            if value.ndim != 1:
                raise OnnxParityError(
                    f"observation field {field!r} shape must be one-dimensional"
                )
            if value.dtype != np.dtype(np.float32):
                raise OnnxParityError(
                    f"observation field {field!r} dtype must be float32; got {value.dtype}"
                )
            if not np.isfinite(value).all():
                raise OnnxParityError(
                    f"observation field {field!r} contains non-finite values"
                )
            frozen = np.array(value, copy=True)
            frozen.setflags(write=False)
            self._reference[field] = frozen
            self.audit.append(
                {
                    "field": field,
                    "shape": list(frozen.shape),
                    "dtype": str(frozen.dtype),
                    "policy_input": field == self.POLICY_INPUT_FIELD,
                }
            )

    def __call__(self, flat_observations: np.ndarray) -> dict[str, Any]:
        import jax.numpy as jnp

        flat = np.asarray(flat_observations)
        policy_reference = self._reference[self.POLICY_INPUT_FIELD]
        if flat.ndim != 2:
            raise OnnxParityError("flat observation batch must be two-dimensional")
        if flat.dtype != policy_reference.dtype:
            raise OnnxParityError(
                "flat observation dtype must match the frozen policy field dtype"
            )
        if flat.shape[1] != policy_reference.shape[0]:
            raise OnnxParityError(
                "flat observation length does not match the frozen policy field: "
                f"{flat.shape[1]} != {policy_reference.shape[0]}"
            )
        if not np.isfinite(flat).all():
            raise OnnxParityError("flat observations contain non-finite values")

        batch_size = flat.shape[0]
        structured: dict[str, Any] = {}
        for field in self.FIELD_ORDER:
            if field == self.POLICY_INPUT_FIELD:
                structured[field] = jnp.asarray(flat)
            else:
                reference = jnp.asarray(self._reference[field])
                structured[field] = jnp.broadcast_to(
                    reference, (batch_size, *reference.shape)
                )
        return structured


def generate_normalized_observations(
    *, seed: int, sample_count: int, observation_size: int
) -> np.ndarray:
    if sample_count < 1 or observation_size < 1:
        raise ValueError("sample_count and observation_size must be positive")
    observations = np.random.default_rng(seed).standard_normal(
        (sample_count, observation_size)
    ).astype(np.float32)
    mean = observations.mean(dtype=np.float64)
    std = observations.std(dtype=np.float64)
    if not np.isfinite(std) or std == 0:
        raise ValueError("cannot normalize generated observations")
    return ((observations - mean) / std).astype(np.float32)


def _policy_array(value: Any) -> np.ndarray:
    if isinstance(value, tuple):
        value = value[0]
    return np.asarray(value)


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def verify_onnx_parity(
    jax_policy: Callable[[Any], Any],
    onnx_path: str | Path,
    observations: np.ndarray,
    report_path: str | Path,
    *,
    jax_observation_adapter: Callable[[np.ndarray], Any] | None = None,
) -> dict[str, Any]:
    import onnxruntime as ort

    samples = np.array(observations, dtype=np.float32, copy=True)
    samples.setflags(write=False)
    report_file = Path(report_path)
    base: dict[str, Any] = {"passed": False, "sample_count": int(samples.shape[0])}

    try:
        if samples.ndim != 2 or not np.isfinite(samples).all():
            raise OnnxParityError("observations contain non-finite values or have invalid shape")
        if samples.shape[0] == 0:
            raise OnnxParityError("observation batch must not be empty")
        if isinstance(jax_observation_adapter, StructuredObservationAdapter):
            base["jax_observation_layout"] = jax_observation_adapter.audit
        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        output_name = session.get_outputs()[0].name
        input_name = session.get_inputs()[0].name
        jax_outputs: list[np.ndarray] = []
        onnx_outputs: list[np.ndarray] = []
        for sample_index in range(samples.shape[0]):
            sample = samples[sample_index : sample_index + 1]
            try:
                jax_observations = (
                    jax_observation_adapter(sample)
                    if jax_observation_adapter is not None
                    else sample
                )
                jax_sample = _policy_array(jax_policy(jax_observations))
                onnx_sample = np.asarray(
                    session.run([output_name], {input_name: sample})[0]
                )
                if not np.isfinite(jax_sample).all() or not np.isfinite(
                    onnx_sample
                ).all():
                    raise OnnxParityError("policy output contains non-finite values")
                if jax_sample.shape != onnx_sample.shape:
                    raise OnnxParityError(
                        f"shape mismatch: JAX {jax_sample.shape}, ONNX {onnx_sample.shape}"
                    )
                if jax_sample.dtype != onnx_sample.dtype:
                    raise OnnxParityError(
                        f"dtype mismatch: JAX {jax_sample.dtype}, ONNX {onnx_sample.dtype}"
                    )
            except Exception as error:
                base["failed_sample_index"] = sample_index
                raise OnnxParityError(f"sample {sample_index}: {error}") from error
            jax_outputs.append(jax_sample)
            onnx_outputs.append(onnx_sample)

        jax_output = np.concatenate(jax_outputs, axis=0)
        onnx_output = np.concatenate(onnx_outputs, axis=0)
        base.update(
            {
                "jax_shape": list(jax_output.shape),
                "onnx_shape": list(onnx_output.shape),
                "jax_dtype": str(jax_output.dtype),
                "onnx_dtype": str(onnx_output.dtype),
            }
        )
        errors = np.abs(jax_output - onnx_output)
        maximum = float(errors.max(initial=0.0))
        mean = float(errors.mean()) if errors.size else 0.0
        base.update({"max_abs_error": maximum, "mean_abs_error": mean})
        if maximum > MAX_ABS_ERROR or mean > MEAN_ABS_ERROR:
            failed_sample_index = int(
                np.unravel_index(np.argmax(errors), errors.shape)[0]
            )
            base["failed_sample_index"] = failed_sample_index
            raise OnnxParityError(
                f"sample {failed_sample_index}: ONNX parity thresholds exceeded: "
                f"max_abs_error={maximum}, mean_abs_error={mean}"
            )
        base["passed"] = True
        _write_report(report_file, base)
        return base
    except Exception as error:
        base["error"] = str(error)
        _write_report(report_file, base)
        if isinstance(error, OnnxParityError):
            raise
        raise OnnxParityError(str(error)) from error
