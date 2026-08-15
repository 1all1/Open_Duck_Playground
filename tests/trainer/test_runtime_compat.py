import pytest

from trainer import sim2sim_eval

mjx_env = pytest.importorskip("mujoco_playground._src.mjx_env")


def test_standalone_sim2sim_prepares_real_playground_make_data_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(mjx_env, "init", raising=False)
    assert callable(mjx_env.make_data)
    assert not hasattr(mjx_env, "init")

    prepared = sim2sim_eval.prepare_mjx_runtime()

    assert prepared is mjx_env
    assert mjx_env.init is mjx_env.make_data
    assert sim2sim_eval.prepare_mjx_runtime().init is mjx_env.make_data
