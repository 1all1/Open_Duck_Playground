"""Docker integration tests for the Open Duck training executor.

These tests require a running Docker Engine and are marked with ``@pytest.mark.docker``.
Run them explicitly with::

    pytest tests/api/test_docker_integration.py -m docker -v

They do **not** require a GPU; the fake training image uses ``device_requests=[]``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import docker
import pytest

from open_duck_api.artifacts import parse_latest_progress, read_failure, select_onnx
from open_duck_api.config import DEFAULT_IMAGE
from open_duck_api.docker_executor import DockerExecutor
from open_duck_api.schemas import TaskRecord, TaskStatus

FAKE_IMAGE = "open-duck-api-test:local"
MANAGED_LABEL = "open-duck.managed"
TASK_ID_LABEL = "open-duck.task-id"


def _docker_available() -> bool:
    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _docker_available(),
    reason="Docker Engine is not available",
)


def _ensure_image_built():
    """Build the fake training image if it does not exist."""
    client = docker.from_env()
    try:
        client.images.get(FAKE_IMAGE)
    except docker.errors.ImageNotFound:
        fixture_dir = Path(__file__).resolve().parents[1] / "fixtures" / "fake-training"
        client.images.build(
            path=str(fixture_dir),
            tag=FAKE_IMAGE,
            rm=True,
        )


def _make_task(task_id: str, output_dir: Path, *, image: str = FAKE_IMAGE) -> TaskRecord:
    return TaskRecord(
        id=task_id,
        status=TaskStatus.QUEUED,
        task="flat_terrain_backlash",
        num_timesteps=10_000,
        num_envs=None,
        sim2sim_enabled=True,
        container_id=None,
        image_ref=image,
        output_dir=output_dir,
        current_step=None,
        latest_reward=None,
        latest_loss=None,
        error=None,
        created_at=datetime.now(timezone.utc),
        started_at=None,
        finished_at=None,
    )


def _wait_for_exit(executor: DockerExecutor, container_id: str, task_id: str, timeout: float = 30):
    """Poll the container until it exits or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = executor.inspect(container_id, expected_task_id=task_id)
        if snapshot.status == "exited":
            return snapshot
        time.sleep(0.5)
    pytest.fail(f"container {container_id} did not exit within {timeout}s")


@pytest.fixture(scope="module", autouse=True)
def _build_image():
    _ensure_image_built()
    yield


@pytest.fixture
def executor() -> DockerExecutor:
    client = docker.from_env()
    from types import SimpleNamespace
    settings = SimpleNamespace(shared_gid=None)
    return DockerExecutor(client=client, settings=settings, device_requests=[])


@pytest.fixture
def cleanup_containers():
    """Remove all managed containers after each test."""
    yield
    client = docker.from_env()
    containers = client.containers.list(
        all=True,
        filters={"label": [f"{MANAGED_LABEL}=true"]},
    )
    for c in containers:
        try:
            c.remove(force=True)
        except Exception:
            pass


@pytest.mark.docker
def test_success_container_produces_logs_and_onnx(
    executor: DockerExecutor,
    tmp_path: Path,
    cleanup_containers,
):
    task_id = "ITEST01SUCCESS"
    output_dir = tmp_path / task_id
    task = _make_task(task_id, output_dir)

    container_id = executor.start(task)
    snapshot = _wait_for_exit(executor, container_id, task_id)

    assert snapshot.exit_code == 0

    progress = parse_latest_progress(snapshot.logs)
    assert progress is not None
    assert progress[0] == 2000
    assert progress[1] == 2.5

    onnx_path = select_onnx(output_dir)
    assert onnx_path is not None
    assert onnx_path.stat().st_size > 0


@pytest.mark.docker
def test_failure_container_writes_failure_json(
    executor: DockerExecutor,
    tmp_path: Path,
    cleanup_containers,
):
    task_id = "ITEST01FAILED"
    output_dir = tmp_path / task_id
    task = _make_task(task_id, output_dir)

    container_id = executor.start(task, extra_env={"FAKE_MODE": "fail"})
    snapshot = _wait_for_exit(executor, container_id, task_id)

    assert snapshot.exit_code == 7

    failure = read_failure(output_dir)
    assert failure == "intentional failure"


@pytest.mark.docker
def test_slow_container_can_be_stopped(
    executor: DockerExecutor,
    tmp_path: Path,
    cleanup_containers,
):
    task_id = "ITEST01SLOW"
    output_dir = tmp_path / task_id
    task = _make_task(task_id, output_dir)

    container_id = executor.start(task, extra_env={"FAKE_MODE": "slow"})

    # Give the container a moment to start.
    time.sleep(1)

    snapshot = executor.inspect(container_id, expected_task_id=task_id)
    assert snapshot.status == "running"

    executor.stop(container_id, expected_task_id=task_id)

    # Verify the container has exited.
    snapshot = _wait_for_exit(executor, container_id, task_id, timeout=65)
    assert snapshot.status == "exited"
