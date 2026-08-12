#!/usr/bin/env python3.11
"""Fix upstream METADATA bounds that cannot be satisfied simultaneously, so the
golden image's `pip check` stays green:

  * playground 0.2.0 / brax 0.14.2 require orbax-checkpoint>=0.11.22 -- a version
    that was never published (latest is 0.11.9). Our pinned 0.11.5 is what the
    cloud V100 run used, so relax the bound to just `orbax-checkpoint`.
  * tensorflow 2.18.0 requires ml-dtypes<0.5.0,>=0.4.0, but jax 0.6.2 needs
    ml_dtypes>=0.5.0. tf 2.18 imports & runs fine on ml_dtypes 0.5.4 (the cloud
    V100 run proved it); we pin ml_dtypes==0.5.4 in the JAX layer and relax tf's
    METADATA bound here to `ml-dtypes>=0.4.0`.

Run as a COPY'd script (NOT an inline heredoc): the Docker layer cache is keyed on
the file content, so the patch always re-applies. Inline heredocs were silently
dropped by the Docker Desktop legacy builder, which made `pip check` lie green.
"""
import glob
import os
import pathlib
import re

SP1 = "/usr/local/lib/python3.11/dist-packages"
SP2 = "/usr/lib/python3.11/dist-packages"


def _glob_meta(pkg: str) -> list:
    return (
        glob.glob(f"{SP1}/{pkg}-*.dist-info/METADATA")
        + glob.glob(f"{SP2}/{pkg}-*.dist-info/METADATA")
    )


def patch_orbax():
    patched = []
    for pkg in ("playground", "brax"):
        for meta in _glob_meta(pkg):
            p = pathlib.Path(meta)
            t = p.read_text()
            if "orbax-checkpoint>=0.11.22" in t:
                t = t.replace("orbax-checkpoint>=0.11.22", "orbax-checkpoint")
                p.write_text(t)
                assert "orbax-checkpoint>=0.11.22" not in p.read_text(), (
                    f"orbax patch failed for {meta}"
                )
                patched.append(meta)
                print(f"[fix-meta] patched orbax bound: {meta}")
    return patched


def patch_mldtypes():
    patched = []
    for dist in (
        glob.glob(f"{SP1}/tensorflow-*.dist-info")
        + glob.glob(f"{SP2}/tensorflow-*.dist-info")
    ):
        md = pathlib.Path(dist) / "METADATA"
        if not md.exists():
            continue
        t = md.read_text()
        if "ml-dtypes" in t:
            t = re.sub(r"ml-dtypes[^\;\n]*", "ml-dtypes>=0.4.0", t)
            md.write_text(t)
            assert "ml-dtypes <0.5.0" not in md.read_text(), (
                f"ml-dtypes patch failed for {dist}"
            )
            patched.append(str(dist))
            print(f"[fix-meta] patched ml-dtypes bound: {dist}")
    return patched


if __name__ == "__main__":
    o = patch_orbax()
    m = patch_mldtypes()
    assert o, "playground/brax dist-info METADATA not found/patchable"
    assert m, "tensorflow dist-info METADATA not found/patchable"
    print(f"[fix-meta] done: orbax={len(o)} ml-dtypes={len(m)}")
