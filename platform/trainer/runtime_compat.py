"""Small runtime compatibility boundaries shared by trainer entrypoints."""

from __future__ import annotations

from typing import Any


def ensure_mjx_init_compat(mjx_env_module: Any) -> Any:
    """Install the playground 0.2.0 ``make_data`` equivalent only when needed."""
    if hasattr(mjx_env_module, "init"):
        return mjx_env_module
    make_data = getattr(mjx_env_module, "make_data", None)
    if not callable(make_data):
        raise RuntimeError("mujoco_playground mjx_env has neither init nor make_data")
    setattr(mjx_env_module, "init", make_data)
    return mjx_env_module


def prepare_mjx_runtime() -> Any:
    """Prepare the installed MuJoCo Playground API for Open Duck environments."""
    from mujoco_playground._src import mjx_env

    return ensure_mjx_init_compat(mjx_env)
