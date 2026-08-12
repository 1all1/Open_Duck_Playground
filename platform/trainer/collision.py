# =============================================================================
# collision.py — Open Duck Trainer compatibility shim for mujoco-playground==0.2.0
# -----------------------------------------------------------------------------
# mujoco_playground 0.2.0 (PyPI dist `playground`, import name `mujoco_playground`)
# does NOT ship `mujoco_playground._src.collision`, yet
# `playground.open_duck_mini_v2.joystick` does:
#     from mujoco_playground._src.collision import geoms_colliding
#
# This module provides the missing `geoms_colliding` function (operates on the
# MJX data contact array, per the upstream 0.0.x definition) and an `apply()`
# helper that dynamically locates the installed mujoco_playground package and
# injects the function — NEVER hard-coding a site-packages path.
#
# Importing this module auto-applies the patch (idempotent, guarded), so merely
# `import trainer.collision` makes `from mujoco_playground._src.collision import
# geoms_colliding` succeed afterwards.
# =============================================================================
from __future__ import annotations

import importlib
import importlib.metadata
import os

import jax.numpy as jnp


# --- The proven patch fragment (verbatim from the validated build) ---
def geoms_colliding(data, geom1, geom2):
    """Return whether geom1 and geom2 are in contact (dist <= 0).

    Operates on an MJX data object's contact array.

    Args:
      data: MJX data (or MJD data) with a `.contact` attribute exposing
            `geom1`, `geom2` (int arrays) and `dist` (float array).
      geom1: scalar or array of geom indices.
      geom2: scalar or array of geom indices.

    Returns:
      Boolean array (broadcast over geom1/geom2) indicating contact.
    """
    contact = data.contact
    g1 = contact.geom1
    g2 = contact.geom2
    dist = contact.dist

    # Match both orderings (geom1->geom2 and geom2->geom1).
    pair_match = ((g1 == geom1) & (g2 == geom2)) | ((g1 == geom2) & (g2 == geom1))
    colliding = pair_match & (dist <= 0.0)

    return jnp.any(colliding, axis=-1)


EXPECTED_VERSION = "0.2.0"


def _mp_version() -> str:
    import mujoco_playground  # noqa: F401

    version = getattr(mujoco_playground, "__version__", None)
    if version in (None, "UNKNOWN"):
        try:
            version = importlib.metadata.version("playground")
        except Exception:
            version = "UNKNOWN"
    return version


def _target_path():
    import mujoco_playground._src as _src_pkg

    src_dir = os.path.dirname(os.path.abspath(_src_pkg.__file__))
    return os.path.join(src_dir, "collision.py")


def apply() -> bool:
    """Inject `geoms_colliding` into the installed mujoco_playground._src.collision
    module (creating the module file if 0.2.0 omits it). Returns True on success
    (or if already present), False on a guarded refusal / unexpected error.
    """
    try:
        version = _mp_version()
        if version != EXPECTED_VERSION:
            # Refuse to patch an unknown/future version silently.
            print(
                f"[collision] WARN: expected mujoco_playground=={EXPECTED_VERSION}, "
                f"found {version}. Skipping patch.",
                flush=True,
            )
            return False

        target_path = _target_path()
        target_exists = os.path.exists(target_path)
        existing = ""
        if target_exists:
            with open(target_path, "r", encoding="utf-8") as f:
                existing = f.read()
            if "def geoms_colliding" in existing:
                # Already patched; nothing to do.
                return True

        fragment = (
            "\n\n"
            "# --- BEGIN Open Duck Trainer patch (geoms_colliding) ---\n"
            "import jax.numpy as jnp\n\n"
            "def geoms_colliding(data, geom1, geom2):\n"
            "    contact = data.contact\n"
            "    g1 = contact.geom1\n"
            "    g2 = contact.geom2\n"
            "    dist = contact.dist\n"
            "    pair_match = ((g1 == geom1) & (g2 == geom2)) | ((g1 == geom2) & (g2 == geom1))\n"
            "    colliding = pair_match & (dist <= 0.0)\n"
            "    return jnp.any(colliding, axis=-1)\n"
            "# --- END Open Duck Trainer patch ---\n"
        )

        if target_exists:
            with open(target_path, "a", encoding="utf-8") as f:
                f.write(fragment)
        else:
            header = (
                "# collision.py — created by Open Duck Trainer build patch.\n"
                "# mujoco_playground 0.2.0 does not ship this module; it is required\n"
                "# by playground.open_duck_mini_v2.joystick (geoms_colliding).\n"
            )
            with open(target_path, "w", encoding="utf-8") as f:
                f.write(header + fragment)

        # Re-import to confirm it loads.
        importlib.reload(importlib.import_module("mujoco_playground._src"))
        importlib.import_module("mujoco_playground._src.collision")
        from mujoco_playground._src.collision import geoms_colliding  # noqa: F401

        # Confirm the real consumer imports.
        import playground.open_duck_mini_v2.joystick  # noqa: F401
        print("[collision] OK: geoms_colliding patched and importable.", flush=True)
        return True
    except Exception as e:  # pragma: no cover - defensive
        print(f"[collision] ERROR applying patch: {e}", flush=True)
        return False


# Auto-apply on import (idempotent, guarded).
try:
    apply()
except Exception:
    pass


if __name__ == "__main__":
    import sys

    sys.exit(0 if apply() else 1)
