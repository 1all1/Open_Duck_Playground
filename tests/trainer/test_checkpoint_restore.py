import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.adaptive_train import (
    _call_policy_exporter_from_output_dir,
    _configure_jax_cache,
    _make_policy_for_restored_checkpoint,
    _prepare_runtime_paths,
    _run_checkpoint_acceptance,
    _select_latest_onnx_export,
)
from trainer.runtime_compat import ensure_mjx_init_compat
from trainer.checkpoint_verify import (
    PolicyWarmStartError,
    select_latest_runner_checkpoint,
    verify_policy_warm_start,
)


def _real_policy_checkpoint_payload() -> list[dict]:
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
                    "kernel": np.array([[1.0, -1.0], [0.5, 0.25]], dtype=np.float32),
                    "bias": np.zeros(2, dtype=np.float32),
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


def _save_real_orbax_checkpoint(path: Path, payload: list[dict]) -> None:
    ocp = pytest.importorskip("orbax.checkpoint")
    ocp.PyTreeCheckpointer().save(path.resolve(), payload)


def _make_test_policy(params, deterministic: bool):
    assert deterministic is True
    kernel = np.asarray(params[1]["params"]["dense"]["kernel"])
    bias = np.asarray(params[1]["params"]["dense"]["bias"])

    def policy(observation, _key):
        return np.asarray(observation["state"]) @ kernel + bias, {}

    return policy


def test_restored_orbax_normalizer_is_rehydrated_before_brax_policy_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catch the cloud failure where Brax receives a serialized dict, not state."""

    class FakeUInt64:
        def __init__(self, *, hi, lo) -> None:
            self.hi = hi
            self.lo = lo

    class FakeRunningStatisticsState:
        def __init__(self, **values) -> None:
            self.__dict__.update(values)

    brax = types.ModuleType("brax")
    training = types.ModuleType("brax.training")
    acme = types.ModuleType("brax.training.acme")
    running_statistics = types.ModuleType("brax.training.acme.running_statistics")
    training_types = types.ModuleType("brax.training.types")
    running_statistics.RunningStatisticsState = FakeRunningStatisticsState
    training_types.UInt64 = FakeUInt64
    monkeypatch.setitem(sys.modules, "brax", brax)
    monkeypatch.setitem(sys.modules, "brax.training", training)
    monkeypatch.setitem(sys.modules, "brax.training.acme", acme)
    monkeypatch.setitem(
        sys.modules, "brax.training.acme.running_statistics", running_statistics
    )
    monkeypatch.setitem(sys.modules, "brax.training.types", training_types)

    payload = _real_policy_checkpoint_payload()
    seen = {}

    def runner_policy_factory(params, deterministic: bool):
        seen["normalizer"] = params[0]
        assert deterministic is True
        return lambda _observation, _key: (np.zeros((1, 2), dtype=np.float32), {})

    restored_factory = _make_policy_for_restored_checkpoint(runner_policy_factory)
    policy = restored_factory(payload, deterministic=True)

    assert isinstance(seen["normalizer"], FakeRunningStatisticsState)
    assert isinstance(seen["normalizer"].count, FakeUInt64)
    assert np.array_equal(seen["normalizer"].mean["state"], np.zeros(2, np.float32))
    action, _ = policy({}, None)
    assert action.shape == (1, 2)


def test_real_orbax_checkpoint_proves_only_policy_warm_start_capability(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "2026_08_15_074448_22937600"
    _save_real_orbax_checkpoint(checkpoint, _real_policy_checkpoint_payload())
    report_path = tmp_path / "metrics" / "checkpoint_warm_start.json"

    evidence = verify_policy_warm_start(
        checkpoint,
        make_policy=_make_test_policy,
        report_path=report_path,
        checkpoint_path_for_manifest=checkpoint.name,
    )

    assert evidence == {
        "passed": True,
        "mode": "policy_warm_start",
        "checkpoint_path": "2026_08_15_074448_22937600",
        "restored_components": ["normalizer", "policy", "value"],
        "missing_components": [
            "optimizer_state",
            "training_rng",
            "environment_rng",
            "global_step",
        ],
        "full_training_resume": False,
        "leaf_count": 13,
        "action_shape": [1, 2],
        "action_dtype": "float32",
        "action_finite": True,
    }
    assert json.loads(report_path.read_text(encoding="utf-8")) == evidence


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.pop(), "three-item"),
        (
            lambda payload: payload[0]["mean"].update(
                state=np.array([np.nan, 0.0], dtype=np.float32)
            ),
            "finite",
        ),
        (lambda payload: payload[1].pop("params"), "policy"),
    ],
)
def test_policy_warm_start_rejects_missing_or_nonfinite_real_checkpoint_state(
    tmp_path: Path, mutation, message: str
) -> None:
    payload = _real_policy_checkpoint_payload()
    mutation(payload)
    checkpoint = tmp_path / "damaged"
    _save_real_orbax_checkpoint(checkpoint, payload)

    with pytest.raises(PolicyWarmStartError, match=message):
        verify_policy_warm_start(
            checkpoint,
            make_policy=_make_test_policy,
            report_path=tmp_path / "checkpoint_warm_start.json",
            checkpoint_path_for_manifest="damaged",
        )

    assert not (tmp_path / "checkpoint_warm_start.json").exists()


def test_training_entry_checkpoint_gate_uses_runner_orbax_policy_warm_start(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "2026_08_15_074448_22937600"
    _save_real_orbax_checkpoint(checkpoint, _real_policy_checkpoint_payload())

    evidence = _run_checkpoint_acceptance(
        tmp_path,
        checkpoint_path=checkpoint,
        make_policy=_make_test_policy,
    )

    assert evidence["mode"] == "policy_warm_start"
    assert evidence["checkpoint_path"] == checkpoint.name
    assert evidence["full_training_resume"] is False
    assert not (tmp_path / "checkpoints" / "acceptance-step-0").exists()
    assert not (tmp_path / "checkpoints" / "acceptance-step-1").exists()
    assert json.loads(
        (tmp_path / "metrics" / "checkpoint_warm_start.json").read_text(
            encoding="utf-8"
        )
    ) == evidence


def test_training_entry_selects_latest_real_runner_checkpoint_not_onnx_alias(
    tmp_path: Path,
) -> None:
    older = tmp_path / "2026_08_15_074448_100"
    newer = tmp_path / "2026_08_15_074448_200"
    alias_stem = tmp_path / "ONNX"
    malformed = tmp_path / "2026_08_15_not-a-step"
    for candidate in (older, newer, alias_stem, malformed):
        candidate.mkdir()
        (candidate / "_METADATA").write_text("{}", encoding="utf-8")

    assert select_latest_runner_checkpoint(tmp_path) == newer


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
