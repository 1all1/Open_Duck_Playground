import json
import subprocess
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TEST_IMAGE = "open-duck-train-golden:task3-contract"


def _docker(*args: str, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


@pytest.fixture(scope="module")
def training_image() -> str:
    available = _docker("version", "--format", "{{.Server.Version}}", timeout=30)
    if available.returncode != 0:
        pytest.fail(f"Docker Engine unavailable: {available.stderr}")
    build = _docker(
        "build",
        "--pull=false",
        "--tag",
        TEST_IMAGE,
        "--file",
        "docker/train/Dockerfile",
        ".",
    )
    if build.returncode != 0:
        pytest.fail(f"training image build failed:\n{build.stdout}\n{build.stderr}")
    return TEST_IMAGE


def test_built_training_image_runs_as_non_root_and_has_no_cloud_sdk(
    training_image: str,
) -> None:
    inspected = _docker("image", "inspect", training_image)
    assert inspected.returncode == 0, inspected.stderr
    config = json.loads(inspected.stdout)[0]["Config"]
    assert config["User"] not in {"", "0", "root"}

    sdk_probe = _docker(
        "run",
        "--rm",
        "--entrypoint",
        "python3.11",
        training_image,
        "-c",
        "import importlib.util,sys; sys.exit(1 if importlib.util.find_spec('qcloud_cos') else 0)",
        timeout=60,
    )
    assert sdk_probe.returncode == 0, sdk_probe.stdout + sdk_probe.stderr


def test_formal_entrypoint_fails_before_training_without_nvidia_or_jax_gpu(
    training_image: str,
) -> None:
    result = _docker(
        "run",
        "--rm",
        "-e",
        "CPU_SMOKE_ONLY=0",
        training_image,
        timeout=90,
    )

    assert result.returncode != 0
    combined = result.stdout + result.stderr
    assert "[entrypoint] GPU preflight failed" in combined
    assert "launching adaptive training" not in combined


def test_cpu_smoke_entrypoint_is_the_only_mode_allowed_without_gpu(
    training_image: str,
) -> None:
    result = _docker(
        "run",
        "--rm",
        "-e",
        "CPU_SMOKE_ONLY=1",
        "-e",
        "JAX_PLATFORMS=cpu",
        training_image,
        timeout=180,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "CPU_SMOKE_ONLY=1" in result.stdout
    assert "parity + checkpoint modules import" in result.stdout
    assert "RESULT: 14/14 checks passed" in result.stdout
