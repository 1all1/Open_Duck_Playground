"""Self-contained checkpoint restore-and-continue acceptance gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from trainer.artifact_manifest import sha256_file


REQUIRED_COMPONENTS = frozenset({"optimizer", "policy", "normalizer", "step", "rng"})


class CheckpointRestoreError(RuntimeError):
    """The checkpoint cannot safely resume a training update."""


def _validated_state(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = REQUIRED_COMPONENTS.difference(state)
    extra = set(state).difference(REQUIRED_COMPONENTS)
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            detail.append(f"unknown {', '.join(sorted(extra))}")
        raise CheckpointRestoreError("invalid checkpoint components: " + "; ".join(detail))
    arrays = {name: np.asarray(value) for name, value in state.items()}
    if arrays["step"].shape != () or int(arrays["step"]) < 0:
        raise CheckpointRestoreError("step must be a non-negative scalar")
    for name, value in arrays.items():
        if value.dtype == object or value.size == 0:
            raise CheckpointRestoreError(f"{name} must be a non-empty numeric array")
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise CheckpointRestoreError(f"{name} contains non-finite values")
    return arrays


def save_checkpoint(path: str | Path, state: dict[str, np.ndarray]) -> Path:
    arrays = _validated_state(state)
    checkpoint = Path(path)
    checkpoint.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint / "state.npz"
    np.savez(state_path, **arrays)
    metadata = {
        "schema": "open-duck-checkpoint/v1",
        "sha256": sha256_file(state_path),
        "components": sorted(REQUIRED_COMPONENTS),
    }
    (checkpoint / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return checkpoint


def load_checkpoint(path: str | Path) -> dict[str, np.ndarray]:
    checkpoint = Path(path)
    state_path = checkpoint / "state.npz"
    metadata_path = checkpoint / "metadata.json"
    if not state_path.is_file() or not metadata_path.is_file():
        raise CheckpointRestoreError("checkpoint state.npz or metadata.json is missing")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CheckpointRestoreError(f"checkpoint metadata is corrupt: {error}") from error
    expected_metadata = {"schema", "sha256", "components"}
    if set(metadata) != expected_metadata or metadata.get("schema") != "open-duck-checkpoint/v1":
        raise CheckpointRestoreError("checkpoint metadata has an invalid schema")
    if metadata.get("components") != sorted(REQUIRED_COMPONENTS):
        raise CheckpointRestoreError("checkpoint metadata component list is invalid")
    try:
        actual_digest = sha256_file(state_path)
    except OSError as error:
        raise CheckpointRestoreError(f"checkpoint state cannot be read: {error}") from error
    if metadata.get("sha256") != actual_digest:
        raise CheckpointRestoreError("checkpoint state digest mismatch")
    try:
        with np.load(state_path, allow_pickle=False) as stored:
            restored = {name: np.array(stored[name], copy=True) for name in stored.files}
    except (OSError, ValueError, KeyError) as error:
        raise CheckpointRestoreError(f"checkpoint state is corrupt: {error}") from error
    return _validated_state(restored)


def one_optimizer_step(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    restored = _validated_state(state)
    policy = restored["policy"].astype(np.float32, copy=True)
    optimizer = restored["optimizer"].astype(np.float32, copy=True)
    if policy.shape != optimizer.shape:
        raise CheckpointRestoreError("optimizer and policy shapes differ")
    gradient = policy * np.float32(0.1)
    optimizer = np.float32(0.9) * optimizer + gradient
    policy = policy - np.float32(0.01) * optimizer
    normalizer = restored["normalizer"].astype(np.float32, copy=True)
    normalizer += np.float32(policy.mean() * 1e-3)
    rng64 = restored["rng"].astype(np.uint64)
    rng = ((rng64 * 1664525 + 1013904223) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return {
        "optimizer": optimizer,
        "policy": policy,
        "normalizer": normalizer,
        "step": np.array(int(restored["step"]) + 1, dtype=np.int64),
        "rng": rng,
    }


def verify_checkpoint_restore(
    checkpoint: str | Path,
    *,
    update_fn: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
    continued_checkpoint: str | Path,
    report_path: str | Path,
    checkpoint_path_for_manifest: str,
) -> dict[str, object]:
    restored = load_checkpoint(checkpoint)
    restored_step = int(restored["step"])
    continued = _validated_state(update_fn(restored))
    continued_step = int(continued["step"])
    if continued_step <= restored_step:
        raise CheckpointRestoreError(
            f"continued step {continued_step} did not exceed restored step {restored_step}"
        )
    save_checkpoint(continued_checkpoint, continued)
    persisted = load_checkpoint(continued_checkpoint)
    for component in REQUIRED_COMPONENTS:
        if not np.array_equal(continued[component], persisted[component]):
            raise CheckpointRestoreError(f"continued {component} did not persist exactly")
    report: dict[str, object] = {
        "passed": True,
        "checkpoint_path": checkpoint_path_for_manifest,
        "restored_step": restored_step,
        "continued_step": continued_step,
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
