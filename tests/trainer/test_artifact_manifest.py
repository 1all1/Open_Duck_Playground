import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from trainer.artifact_manifest import build_manifest, publish_onnx_aliases


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _verification() -> dict:
    return {
        "onnx_parity": {"passed": True, "max_abs_error": 1e-6, "sample_count": 16},
        "checkpoint_restore": {
            "passed": True,
            "checkpoint_path": "checkpoints/step-2.npz",
        },
        "sim2sim": {"passed": True, "episodes": 1, "tracking_error": 0.02},
    }


def test_published_best_and_final_onnx_are_byte_identical_and_manifested(tmp_path: Path) -> None:
    source = tmp_path / "exported.onnx"
    source.write_bytes(b"real-onnx-model-bytes")
    best, final = publish_onnx_aliases(source, tmp_path / "onnx")
    checkpoint = tmp_path / "checkpoints" / "step-2.npz"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")

    manifest = build_manifest(tmp_path, verification=_verification())

    digest = hashlib.sha256(b"real-onnx-model-bytes").hexdigest()
    assert best.read_bytes() == final.read_bytes() == source.read_bytes()
    assert hashlib.sha256(best.read_bytes()).hexdigest() == digest
    onnx_artifacts = {
        artifact["path"]: artifact
        for artifact in manifest["artifacts"]
        if artifact["type"] == "onnx_model"
    }
    assert onnx_artifacts["onnx/best.onnx"]["sha256"] == digest
    assert onnx_artifacts["onnx/final.onnx"]["sha256"] == digest

    schema = json.loads(
        (REPOSITORY_ROOT / "contracts" / "artifact-manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    jsonschema.validate(manifest, schema)
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_failed_verification_cannot_create_success_manifest(tmp_path: Path) -> None:
    model = tmp_path / "onnx" / "best.onnx"
    model.parent.mkdir()
    model.write_bytes(b"model")
    verification = _verification()
    verification["checkpoint_restore"]["passed"] = False

    with pytest.raises(ValueError, match="checkpoint_restore"):
        build_manifest(tmp_path, verification=verification)

    assert not (tmp_path / "manifest.json").exists()


def test_manifest_uses_safe_relative_paths_and_real_sha256(tmp_path: Path) -> None:
    artifact = tmp_path / "logs" / "training.log"
    artifact.parent.mkdir()
    artifact.write_bytes(b"finite reward=1.5\n")
    source = tmp_path / "exported.onnx"
    source.write_bytes(b"model")
    publish_onnx_aliases(source, tmp_path / "onnx")
    checkpoint = tmp_path / "checkpoints" / "step-2.npz"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"checkpoint")

    manifest = build_manifest(tmp_path, verification=_verification())
    log_entry = next(item for item in manifest["artifacts"] if item["path"] == "logs/training.log")

    assert log_entry == {
        "path": "logs/training.log",
        "type": "training_log",
        "bytes": len("finite reward=1.5\n".encode()),
        "sha256": hashlib.sha256("finite reward=1.5\n".encode()).hexdigest(),
    }
    assert all(not Path(item["path"]).is_absolute() for item in manifest["artifacts"])
