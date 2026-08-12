# =============================================================================
# artifact_manifest.py — training output inventory + integrity + failure record
# -----------------------------------------------------------------------------
# Produces /opt/training_output/manifest.json listing every produced artifact
# with its file size and SHA-256. Also writes failure.json on hard errors.
# (spec sections twelve / eleven)
# =============================================================================
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def sha256_file(path: str) -> Optional[str]:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def file_info(path: str) -> Dict[str, Any]:
    try:
        st = os.stat(path)
        return {
            "name": os.path.basename(path),
            "path": path,
            "size_bytes": st.st_size,
            "sha256": sha256_file(path),
        }
    except OSError:
        return {"name": os.path.basename(path), "path": path, "error": "stat_failed"}


def _scan_dir(d: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not os.path.isdir(d):
        return out
    for root, _dirs, files in os.walk(d):
        for fn in sorted(files):
            out.append(file_info(os.path.join(root, fn)))
    return out


def build_manifest(
    output_dir: str,
    task_id: str = "",
    commit: str = "",
    deps_image: str = "",
    golden_image: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Scan standard output subdirs and write manifest.json. Returns the dict."""
    manifest = {
        "schema": "open-duck-train-manifest/v1",
        "task_id": task_id,
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "source_commit": commit,
        "deps_image": deps_image,
        "golden_image": golden_image,
        "outputs": {
            "checkpoints": _scan_dir(os.path.join(output_dir, "checkpoints")),
            "tensorboard": _scan_dir(os.path.join(output_dir, "tensorboard")),
            "metrics": _scan_dir(os.path.join(output_dir, "metrics")),
            "logs": _scan_dir(os.path.join(output_dir, "logs")),
            "onnx": _scan_dir(os.path.join(output_dir, "onnx")),
            "sim2sim": _scan_dir(os.path.join(output_dir, "sim2sim")),
        },
        "extra": extra or {},
    }
    out_path = os.path.join(output_dir, "manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def write_failure(
    output_dir: str,
    error: str,
    detail: Optional[Dict[str, Any]] = None,
) -> str:
    """Write failure.json and return its path. Training must always record this
    on a hard error (spec section eleven)."""
    rec = {
        "schema": "open-duck-train-failure/v1",
        "failed_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "error": str(error),
        "detail": detail or {},
    }
    out_path = os.path.join(output_dir, "failure.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
    except OSError:
        pass
    return out_path
