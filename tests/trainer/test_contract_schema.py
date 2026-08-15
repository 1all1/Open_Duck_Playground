"""Runtime-contract schema validation for Training hand-offs."""

import json
from pathlib import Path

import jsonschema
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPOSITORY_ROOT / "contracts"


def load_schema(name: str) -> dict:
    with (CONTRACTS_DIR / name).open(encoding="utf-8") as schema_file:
        return json.load(schema_file)


def valid_training_config() -> dict:
    return {
        "task": "walk_flat",
        "seed": 42,
        "timesteps": 1_000_000,
        "evals": {"interval": 10_000, "episodes": 5},
        "envs": {"num_envs": 4, "max_episode_steps": 1_000},
        "checkpoint": {"interval": 50_000, "resume_from": None},
        "sim2sim": {"enabled": True, "episodes": 10},
        "output": {"directory": "runs/walk_flat", "artifact_prefix": "walk-flat"},
    }


def valid_artifact_manifest() -> dict:
    return {
        "schema": "open-duck-train-manifest/v1",
        "artifacts": [
            {
                "path": "models/policy.onnx",
                "type": "onnx_model",
                "bytes": 4096,
                "sha256": "a" * 64,
            },
            {
                "path": "checkpoints/latest.zip",
                "type": "checkpoint",
                "bytes": 8192,
                "sha256": "b" * 64,
            },
        ],
        "verification": {
            "onnx_parity": {
                "passed": True,
                "max_abs_error": 0.001,
                "sample_count": 256,
            },
            "checkpoint_restore": {
                "passed": True,
                "checkpoint_path": "checkpoints/latest.zip",
            },
            "sim2sim": {"passed": True, "episodes": 10, "tracking_error": 0.04},
        },
    }


def test_training_config_schema_accepts_runtime_payload() -> None:
    jsonschema.Draft202012Validator.check_schema(load_schema("training-config.schema.json"))
    jsonschema.validate(valid_training_config(), load_schema("training-config.schema.json"))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.update(command="powershell -EncodedCommand ..."), "command"),
        (lambda payload: payload["sim2sim"].update(host_mount="C:/"), "host_mount"),
    ],
)
def test_training_config_schema_rejects_unknown_dangerous_fields(mutation, message: str) -> None:
    payload = valid_training_config()
    mutation(payload)

    with pytest.raises(jsonschema.ValidationError, match=message):
        jsonschema.validate(payload, load_schema("training-config.schema.json"))


def test_artifact_manifest_schema_accepts_integrity_and_validation_evidence() -> None:
    jsonschema.Draft202012Validator.check_schema(load_schema("artifact-manifest.schema.json"))
    jsonschema.validate(valid_artifact_manifest(), load_schema("artifact-manifest.schema.json"))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload["artifacts"][0].update(path="../policy.onnx"), "path"),
        (lambda payload: payload["artifacts"][0].update(sha256="not-a-digest"), "sha256"),
        (lambda payload: payload["verification"].update(command="rm -rf /"), "command"),
    ],
)
def test_artifact_manifest_schema_rejects_unsafe_or_unverifiable_values(mutation, message: str) -> None:
    payload = valid_artifact_manifest()
    mutation(payload)

    with pytest.raises(jsonschema.ValidationError, match=message):
        jsonschema.validate(payload, load_schema("artifact-manifest.schema.json"))
