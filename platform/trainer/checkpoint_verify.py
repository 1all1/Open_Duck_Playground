"""Validate the exact policy warm-start capability of a real Brax checkpoint."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

import numpy as np


class PolicyWarmStartError(RuntimeError):
    """A real runner checkpoint cannot safely reconstruct an inference policy."""


RESTORED_COMPONENTS = ["normalizer", "policy", "value"]
MISSING_COMPONENTS = [
    "optimizer_state",
    "training_rng",
    "environment_rng",
    "global_step",
]


def select_latest_runner_checkpoint(output_dir: str | Path) -> Path:
    """Return the highest-step real runner Orbax checkpoint in an output tree."""
    candidates: list[tuple[int, Path]] = []
    for path in Path(output_dir).iterdir():
        if not path.is_dir() or not (path / "_METADATA").is_file():
            continue
        try:
            step = int(path.name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, path))
    if not candidates:
        raise PolicyWarmStartError("training output has no real runner Orbax checkpoint")
    return max(candidates, key=lambda item: item[0])[1]


def _numeric_array(value: Any, label: str, *, dtype: np.dtype | None = None) -> np.ndarray:
    array = np.asarray(value)
    if array.size == 0 or not np.issubdtype(array.dtype, np.number):
        raise PolicyWarmStartError(f"{label} must be a non-empty numeric array")
    if dtype is not None and array.dtype != dtype:
        raise PolicyWarmStartError(f"{label} must have dtype {dtype.name}")
    if not np.isfinite(array).all():
        raise PolicyWarmStartError(f"{label} must contain only finite values")
    return array


def _mapping(value: Any, label: str, required: set[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != required:
        raise PolicyWarmStartError(
            f"{label} must contain exactly {', '.join(sorted(required))}"
        )
    return value


def _validate_normalizer(normalizer: Any) -> Mapping[str, Any]:
    state = _mapping(
        normalizer,
        "normalizer",
        {"count", "mean", "std", "std_eps", "summed_variance"},
    )
    count = _mapping(state["count"], "normalizer count", {"hi", "lo"})
    for name in ("hi", "lo"):
        value = _numeric_array(count[name], f"normalizer count {name}", dtype=np.dtype("uint32"))
        if value.shape != ():
            raise PolicyWarmStartError(f"normalizer count {name} must be scalar")

    mean = state["mean"]
    std = state["std"]
    variance = state["summed_variance"]
    if not isinstance(mean, Mapping) or not mean:
        raise PolicyWarmStartError("normalizer mean must be a non-empty observation mapping")
    fields = set(mean)
    if not isinstance(std, Mapping) or set(std) != fields:
        raise PolicyWarmStartError("normalizer std fields must match mean fields")
    if not isinstance(variance, Mapping) or set(variance) != fields:
        raise PolicyWarmStartError("normalizer summed_variance fields must match mean fields")
    for field in sorted(fields):
        mean_value = _numeric_array(
            mean[field], f"normalizer mean {field}", dtype=np.dtype("float32")
        )
        std_value = _numeric_array(
            std[field], f"normalizer std {field}", dtype=np.dtype("float32")
        )
        variance_value = _numeric_array(
            variance[field],
            f"normalizer summed_variance {field}",
            dtype=np.dtype("float32"),
        )
        if mean_value.ndim != 1 or std_value.shape != mean_value.shape:
            raise PolicyWarmStartError(
                f"normalizer {field} mean/std shapes must match one-dimensional observations"
            )
        if variance_value.shape != mean_value.shape:
            raise PolicyWarmStartError(
                f"normalizer {field} summed_variance shape must match mean"
            )
    std_eps = _numeric_array(
        state["std_eps"], "normalizer std_eps", dtype=np.dtype("float32")
    )
    if std_eps.shape != ():
        raise PolicyWarmStartError("normalizer std_eps must be scalar")
    return state


def _validate_network(component: Any, label: str) -> Mapping[str, Any]:
    network = _mapping(component, label, {"params"})
    params = network["params"]
    if not isinstance(params, Mapping) or not params:
        raise PolicyWarmStartError(f"{label} params must be a non-empty mapping")
    leaves = _tree_leaves(params)
    if not leaves:
        raise PolicyWarmStartError(f"{label} params must have numeric leaves")
    for index, leaf in enumerate(leaves):
        _numeric_array(leaf, f"{label} leaf {index}", dtype=np.dtype("float32"))
    return network


def _tree_leaves(value: Any) -> list[Any]:
    if isinstance(value, Mapping):
        leaves: list[Any] = []
        for key in sorted(value):
            leaves.extend(_tree_leaves(value[key]))
        return leaves
    if isinstance(value, (list, tuple)):
        leaves = []
        for item in value:
            leaves.extend(_tree_leaves(item))
        return leaves
    return [value]


def _restore_orbax_checkpoint(checkpoint: Path) -> Any:
    try:
        from orbax import checkpoint as ocp

        return ocp.PyTreeCheckpointer().restore(checkpoint.resolve())
    except Exception as error:
        raise PolicyWarmStartError(f"real Orbax checkpoint restore failed: {error}") from error


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def verify_policy_warm_start(
    checkpoint: str | Path,
    *,
    make_policy: Callable[..., Any],
    report_path: str | Path,
    checkpoint_path_for_manifest: str,
) -> dict[str, Any]:
    """Restore and validate the exact capability of a runner Orbax checkpoint."""
    checkpoint_path = Path(checkpoint)
    report_file = Path(report_path)
    if report_file.exists():
        report_file.unlink()
    if not checkpoint_path.is_dir():
        raise PolicyWarmStartError("real Orbax checkpoint directory is missing")

    restored = _restore_orbax_checkpoint(checkpoint_path)
    if not isinstance(restored, (list, tuple)) or len(restored) != 3:
        raise PolicyWarmStartError(
            "runner checkpoint must be a three-item normalizer/policy/value payload"
        )
    normalizer = _validate_normalizer(restored[0])
    _validate_network(restored[1], "policy")
    _validate_network(restored[2], "value")

    try:
        import jax

        inference = make_policy(restored, deterministic=True)
        observation = {
            field: np.asarray(value, dtype=np.float32)[None, ...]
            for field, value in normalizer["mean"].items()
        }
        try:
            result = inference(observation, jax.random.PRNGKey(0))
        except TypeError:
            result = inference(observation)
        action = np.asarray(result[0] if isinstance(result, tuple) else result)
    except PolicyWarmStartError:
        raise
    except Exception as error:
        raise PolicyWarmStartError(
            f"restored checkpoint could not reconstruct an inference policy: {error}"
        ) from error
    if action.ndim != 2 or action.shape[0] != 1 or action.shape[1] < 1:
        raise PolicyWarmStartError("restored policy action must have shape (1, action_size)")
    _numeric_array(action, "restored policy action", dtype=np.dtype("float32"))

    evidence: dict[str, Any] = {
        "passed": True,
        "mode": "policy_warm_start",
        "checkpoint_path": checkpoint_path_for_manifest,
        "restored_components": RESTORED_COMPONENTS,
        "missing_components": MISSING_COMPONENTS,
        "full_training_resume": False,
        "leaf_count": len(_tree_leaves(restored)),
        "action_shape": list(action.shape),
        "action_dtype": str(action.dtype),
        "action_finite": True,
    }
    _write_json_atomic(report_file, evidence)
    return evidence
