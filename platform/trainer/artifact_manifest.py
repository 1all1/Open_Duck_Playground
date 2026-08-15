"""Create schema-conformant, digest-backed training artifact records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_onnx_aliases(
    selected_model: str | Path, onnx_directory: str | Path
) -> tuple[Path, Path]:
    source = Path(selected_model)
    if not source.is_file():
        raise FileNotFoundError(f"selected ONNX model does not exist: {source}")
    destination = Path(onnx_directory)
    destination.mkdir(parents=True, exist_ok=True)
    best = destination / "best.onnx"
    final = destination / "final.onnx"
    if source.resolve() != best.resolve():
        shutil.copyfile(source, best)
    shutil.copyfile(best, final)
    if sha256_file(best) != sha256_file(final):
        raise RuntimeError("best.onnx and final.onnx are not byte-identical")
    return best, final


def _artifact_type(relative_path: str) -> str:
    path = Path(relative_path)
    if path.suffix.lower() == ".onnx":
        return "onnx_model"
    if relative_path.startswith("checkpoints/"):
        return "checkpoint"
    if relative_path.startswith("logs/") or path.suffix.lower() == ".log":
        return "training_log"
    if relative_path.startswith(("metrics/", "sim2sim/")) or path.name == "onnx_parity.json":
        return "metrics"
    return "metadata"


def _artifacts(output_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(candidate for candidate in output_dir.rglob("*") if candidate.is_file()):
        if path.name in {"manifest.json", "failure.json"}:
            continue
        relative = path.relative_to(output_dir).as_posix()
        records.append(
            {
                "path": relative,
                "type": _artifact_type(relative),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return records


def _require_successful_verification(
    output_dir: Path, verification: dict[str, Any]
) -> None:
    for gate in ("onnx_parity", "checkpoint_restore", "sim2sim"):
        evidence = verification.get(gate)
        if not isinstance(evidence, dict) or evidence.get("passed") is not True:
            raise ValueError(f"{gate} verification did not pass")
    parity = verification["onnx_parity"]
    sim2sim = verification["sim2sim"]
    for label, value in (
        ("max_abs_error", parity.get("max_abs_error")),
        ("tracking_error", sim2sim.get("tracking_error")),
    ):
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
    checkpoint = output_dir / verification["checkpoint_restore"].get(
        "checkpoint_path", ""
    )
    if not checkpoint.exists() or (
        checkpoint.is_dir() and not any(path.is_file() for path in checkpoint.rglob("*"))
    ):
        raise ValueError("checkpoint_restore checkpoint_path is missing")
    best = output_dir / "onnx" / "best.onnx"
    final = output_dir / "onnx" / "final.onnx"
    if not best.is_file() or not final.is_file() or sha256_file(best) != sha256_file(final):
        raise ValueError("best.onnx and final.onnx must both exist and be byte-identical")


def build_manifest(
    output_dir: str | Path,
    *,
    verification: dict[str, Any],
    required_artifact_paths: tuple[str, ...] = (),
    **_obsolete_metadata: Any,
) -> dict[str, Any]:
    root = Path(output_dir)
    _require_successful_verification(root, verification)
    for relative_path in required_artifact_paths:
        required = root / relative_path
        if not required.is_file():
            raise ValueError(f"required manifest artifact is missing: {relative_path}")
    manifest = {
        "schema": "open-duck-train-manifest/v1",
        "artifacts": _artifacts(root),
        "verification": verification,
    }
    if not manifest["artifacts"]:
        raise ValueError("cannot create an empty success manifest")
    actual_paths = {artifact["path"] for artifact in manifest["artifacts"]}
    missing_records = set(required_artifact_paths).difference(actual_paths)
    if missing_records:
        raise ValueError(
            "required manifest artifacts were not recorded: "
            + ", ".join(sorted(missing_records))
        )
    manifest_path = root / "manifest.json"
    temporary = root / ".manifest.json.tmp"
    temporary.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, manifest_path)
    return manifest


def write_failure(
    output_dir: str | Path, error: str, detail: dict[str, Any] | None = None
) -> str:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    success_manifest = root / "manifest.json"
    if success_manifest.exists():
        success_manifest.unlink()
    record = {
        "schema": "open-duck-train-failure/v1",
        "failed_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "error": str(error),
        "detail": detail or {},
    }
    failure_path = root / "failure.json"
    failure_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return str(failure_path)
