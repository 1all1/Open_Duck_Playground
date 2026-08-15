import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.adaptive_train import (
    _call_policy_exporter_from_output_dir,
    _configure_jax_cache,
    _prepare_runtime_paths,
    _run_checkpoint_acceptance,
    _select_latest_onnx_export,
)
from trainer.runtime_compat import ensure_mjx_init_compat
from trainer.artifact_manifest import write_failure
from trainer.checkpoint_verify import (
    CheckpointRestoreError,
    load_checkpoint,
    one_optimizer_step,
    save_checkpoint,
    verify_checkpoint_restore,
)


def _state(step: int = 7) -> dict[str, np.ndarray]:
    return {
        "optimizer": np.array([0.25, -0.5], dtype=np.float32),
        "policy": np.array([1.0, -2.0], dtype=np.float32),
        "normalizer": np.array([[0.1, -0.2], [1.2, 0.8]], dtype=np.float32),
        "step": np.array(step, dtype=np.int64),
        "rng": np.array([123, 456], dtype=np.uint32),
    }


def test_checkpoint_reloads_every_training_component_and_continues_one_step(
    tmp_path: Path,
) -> None:
    initial = _state()
    checkpoint = tmp_path / "checkpoints" / "step-7"
    save_checkpoint(checkpoint, initial)
    for value in initial.values():
        value[...] = 0

    restored = load_checkpoint(checkpoint)
    np.testing.assert_array_equal(
        restored["optimizer"], np.array([0.25, -0.5], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        restored["policy"], np.array([1.0, -2.0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        restored["normalizer"],
        np.array([[0.1, -0.2], [1.2, 0.8]], dtype=np.float32),
    )
    assert int(restored["step"]) == 7
    np.testing.assert_array_equal(
        restored["rng"], np.array([123, 456], dtype=np.uint32)
    )

    continued = tmp_path / "checkpoints" / "step-8"
    report = verify_checkpoint_restore(
        checkpoint,
        update_fn=one_optimizer_step,
        continued_checkpoint=continued,
        report_path=tmp_path / "checkpoint_restore.json",
        checkpoint_path_for_manifest="checkpoints/step-8/state.npz",
    )
    reloaded = load_checkpoint(continued)

    assert report == {
        "passed": True,
        "checkpoint_path": "checkpoints/step-8/state.npz",
        "restored_step": 7,
        "continued_step": 8,
    }
    assert int(reloaded["step"]) == 8
    assert not np.array_equal(reloaded["policy"], restored["policy"])
    assert not np.array_equal(reloaded["optimizer"], restored["optimizer"])
    assert not np.array_equal(reloaded["normalizer"], restored["normalizer"])
    assert not np.array_equal(reloaded["rng"], restored["rng"])
    assert json.loads(
        (tmp_path / "checkpoint_restore.json").read_text(encoding="utf-8")
    ) == report


@pytest.mark.parametrize("damage", ["missing_state", "missing_metadata", "corrupt_state"])
def test_missing_or_corrupt_checkpoint_fails_without_success_manifest(
    tmp_path: Path, damage: str
) -> None:
    checkpoint = tmp_path / "checkpoints" / "step-7"
    save_checkpoint(checkpoint, _state())
    stale_manifest = tmp_path / "manifest.json"
    stale_manifest.write_text('{"stale": true}', encoding="utf-8")
    if damage == "missing_state":
        (checkpoint / "state.npz").unlink()
    elif damage == "missing_metadata":
        (checkpoint / "metadata.json").unlink()
    else:
        (checkpoint / "state.npz").write_bytes(b"not-an-npz")

    with pytest.raises(CheckpointRestoreError):
        try:
            verify_checkpoint_restore(
                checkpoint,
                update_fn=one_optimizer_step,
                continued_checkpoint=tmp_path / "checkpoints" / "step-8",
                report_path=tmp_path / "checkpoint_restore.json",
                checkpoint_path_for_manifest="checkpoints/step-8/state.npz",
            )
        except CheckpointRestoreError as error:
            write_failure(tmp_path, str(error), {"phase": "checkpoint_restore"})
            raise

    assert (tmp_path / "failure.json").is_file()
    assert not stale_manifest.exists()
    assert not (tmp_path / "checkpoints" / "step-8").exists()


def test_checkpoint_with_missing_training_component_is_rejected(tmp_path: Path) -> None:
    state = _state()
    del state["rng"]

    with pytest.raises(CheckpointRestoreError, match="rng"):
        save_checkpoint(tmp_path / "incomplete", state)


def test_training_entry_checkpoint_acceptance_restores_and_continues(tmp_path: Path) -> None:
    evidence = _run_checkpoint_acceptance(tmp_path)

    assert evidence["passed"] is True
    assert evidence["checkpoint_path"] == "checkpoints/acceptance-step-1/state.npz"
    assert int(load_checkpoint(tmp_path / "checkpoints" / "acceptance-step-1")["step"]) == 1


def test_training_entry_selects_latest_real_export_not_compatibility_aliases(
    tmp_path: Path,
) -> None:
    older = tmp_path / "2026_08_15_1.onnx"
    newer = tmp_path / "2026_08_15_2.onnx"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "best.onnx").write_bytes(b"alias")
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))

    assert _select_latest_onnx_export(tmp_path) == newer


def test_training_entry_rejects_missing_real_onnx_export(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export"):
        _select_latest_onnx_export(tmp_path)


def test_training_entry_runs_from_repository_root_and_keeps_output_cache_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    relative_asset = repository / "playground" / "robot" / "data.bin"
    relative_asset.parent.mkdir(parents=True)
    relative_asset.write_bytes(b"asset")
    output = tmp_path / "output"
    monkeypatch.chdir(tmp_path)

    cache = _prepare_runtime_paths(output, repository)

    assert Path.cwd() == repository
    assert Path("playground/robot/data.bin").read_bytes() == b"asset"
    assert cache == output / "jax_cache"
    assert cache.is_dir()


def test_policy_exporter_relative_compatibility_write_is_scoped_to_output_and_restores_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "read-only-repository"
    output = tmp_path / "output"
    repository.mkdir()
    output.mkdir()
    monkeypatch.chdir(repository)

    seen_cwds: list[Path] = []

    def original_exporter() -> str:
        seen_cwds.append(Path.cwd())
        Path("ONNX.onnx").write_bytes(b"compatibility-model")
        return "exported"

    # Characterize the unwrapped upstream behavior: its hard-coded relative
    # compatibility write lands beside the repository rather than in OUTPUT_DIR.
    assert original_exporter() == "exported"
    assert (repository / "ONNX.onnx").is_file()
    assert not (output / "ONNX.onnx").exists()
    (repository / "ONNX.onnx").unlink()
    seen_cwds.clear()

    assert _call_policy_exporter_from_output_dir(original_exporter, output) == "exported"
    assert seen_cwds == [output]
    assert (output / "ONNX.onnx").read_bytes() == b"compatibility-model"
    assert Path.cwd() == repository


def test_policy_exporter_restores_cwd_when_upstream_export_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = tmp_path / "repository"
    output = tmp_path / "output"
    repository.mkdir()
    output.mkdir()
    monkeypatch.chdir(repository)

    def failing_exporter() -> None:
        assert Path.cwd() == output
        raise RuntimeError("upstream export failed")

    with pytest.raises(RuntimeError, match="upstream export failed"):
        _call_policy_exporter_from_output_dir(failing_exporter, output)

    assert Path.cwd() == repository


def test_runner_jax_cache_is_reset_to_output_mount(tmp_path: Path) -> None:
    import jax

    cache = tmp_path / "jax_cache"
    cache.mkdir()
    _configure_jax_cache(cache)

    assert Path(jax.config.jax_compilation_cache_dir) == cache


def test_missing_mjx_init_uses_equivalent_make_data_without_overwriting_existing() -> None:
    def make_data(*args, **kwargs):
        return args, kwargs

    module = SimpleNamespace(make_data=make_data)
    ensure_mjx_init_compat(module)
    assert module.init is make_data

    def existing():
        return "existing"

    module_with_init = SimpleNamespace(init=existing, make_data=make_data)
    ensure_mjx_init_compat(module_with_init)
    assert module_with_init.init is existing
