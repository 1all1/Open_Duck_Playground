from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "scripts" / "cloud"
COMMON = CLOUD / "common.sh"
PREFLIGHT = CLOUD / "gpu_preflight.sh"
RUNNER = CLOUD / "run_direct_acceptance.sh"


def _bash() -> str:
    command = shutil.which("bash")
    if not command:
        pytest.fail("bash is required for cloud shell contract tests")
    return command


def run_script(values: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(values)
    return subprocess.run(
        [_bash(), str(RUNNER), *args],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


def test_formal_configuration_is_exact():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "NUM_TIMESTEPS=22937600",
        "NUM_EVALS=15",
        "NUM_ENVS=2048",
        "SIM2SIM_DURATION_SECONDS=30",
        "--network none",
        "--gpus all",
        "--read-only",
    ):
        assert item in text


def test_short_configuration_is_exact():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "NUM_TIMESTEPS=1638400",
        "NUM_EVALS=2",
        "NUM_ENVS=512",
        "SIM2SIM_ENABLED=0",
    ):
        assert item in text


@pytest.mark.skipif(os.name == "nt", reason="Windows bash cannot execute a non-ASCII worktree path; run on Ubuntu CI")
def test_runner_rejects_mutable_image_reference(tmp_path: Path):
    result = run_script(
        {"TRAINING_IMAGE": "registry/repo:latest", "MODE": "short"},
        "--mode",
        "short",
        "--training-image",
        "registry/repo:latest",
        "--evidence-dir",
        str(tmp_path),
        "--output-volume",
        "open-duck-test-volume",
    )
    assert result.returncode != 0
    assert "sha256" in (result.stdout + result.stderr).lower()


def test_runner_requires_digest_and_has_auditable_labels():
    text = RUNNER.read_text(encoding="utf-8")
    assert 'require_digest_ref "$TRAINING_IMAGE"' in text
    assert "open-duck.task=cloud-training-direct" in text
    assert "open-duck.run_id=$RUN_ID" in text
    assert 'RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"' in text
    assert 'docker volume create' in text
    assert 'TASK_LABEL=open-duck.task=cloud-training-direct' in text
    assert 'RUN_LABEL="open-duck.run_id=$RUN_ID"' in text


def test_runner_has_failure_semantics_and_exact_cleanup():
    text = RUNNER.read_text(encoding="utf-8")
    assert "set -Eeuo pipefail" in text
    assert 'success.json' in text
    assert "wait_result != 0" in text
    assert "safe_cleanup_resource" in text
    assert 'TASK_LABEL=open-duck.task=cloud-training-direct' in text
    assert 'RUN_LABEL="open-duck.run_id=$RUN_ID"' in text
    assert "docker inspect" in text
    assert "OOMKilled" in text
    assert "ExitCode" in text
    assert "trainer.finalize_acceptance" in text


def test_runner_enforces_container_hardening_and_mounts():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "--gpus all",
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 4096",
        "--shm-size 16g",
        "--volume \"${OUTPUT_VOLUME}:/opt/training_output\"",
    ):
        assert item in text


def test_preflight_records_required_probes_and_stop_thresholds():
    text = PREFLIGHT.read_text(encoding="utf-8")
    for item in (
        "uname -a",
        "/etc/os-release",
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
        "docker version",
        "docker info",
        "docker system info",
        "df -h",
        "free -h",
        "jax.devices()",
        "CudaDevice",
        "RepoDigests",
        "80 GiB",
        "24 GiB",
    ):
        assert item in text
    assert "require_digest_ref \"$TRAINING_IMAGE\"" in text


def test_common_helpers_are_auditable_and_secret_safe():
    text = COMMON.read_text(encoding="utf-8")
    for item in (
        "require_command()",
        "require_digest_ref()",
        "run_and_record()",
        "sha256_file()",
        "safe_cleanup_resource()",
        "sha256sum",
        "date -u",
        "argv",
        "cwd",
        "exit",
    ):
        assert item in text
    assert "SECRET_VALUE" not in text


def test_scripts_are_unprivileged_and_fail_closed():
    for script in (COMMON, PREFLIGHT, RUNNER):
        text = script.read_text(encoding="utf-8")
        assert "set -Eeuo pipefail" in text
        assert "eval " not in text
    assert "rm -rf /" not in RUNNER.read_text(encoding="utf-8")
