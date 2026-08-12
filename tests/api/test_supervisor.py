import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from open_duck_api.docker_executor import (
    ContainerSnapshot,
    ManagedContainerNotFound,
)
from open_duck_api.schemas import TERMINAL_STATUSES, TaskRecord, TaskStatus
from open_duck_api.supervisor import TaskSupervisor


class FakeStore:
    def __init__(self) -> None:
        self.records: dict[str, TaskRecord] = {}

    def add(self, task: TaskRecord) -> TaskRecord:
        self.records[task.id] = task
        return task

    def get(self, task_id: str) -> TaskRecord:
        return self.records[task_id]

    def list(self) -> list[TaskRecord]:
        return list(self.records.values())

    def update_progress(
        self,
        task_id: str,
        *,
        step: int,
        reward: float,
    ) -> TaskRecord:
        current = self.get(task_id)
        updated = current.model_copy(
            update={
                "current_step": step,
                "latest_reward": reward,
            }
        )
        self.records[task_id] = updated
        return updated

    def transition(
        self,
        task_id: str,
        allowed_from: set[TaskStatus],
        new_status: TaskStatus,
        *,
        container_id: str | None = None,
        error: str | None = None,
    ) -> TaskRecord:
        current = self.get(task_id)

        if current.status not in allowed_from:
            raise AssertionError(f"unexpected transition from {current.status}")

        updates: dict[str, object] = {"status": new_status}

        if container_id is not None:
            updates["container_id"] = container_id

        if error is not None:
            updates["error"] = error

        if new_status is TaskStatus.RUNNING and current.started_at is None:
            updates["started_at"] = datetime.now(timezone.utc)

        if new_status in TERMINAL_STATUSES:
            updates["finished_at"] = datetime.now(timezone.utc)

        updated = current.model_copy(update=updates)
        self.records[task_id] = updated
        return updated


class FakeExecutor:
    def __init__(self) -> None:
        self.snapshots: dict[str, ContainerSnapshot] = {}
        self.discovered: dict[str, str] = {}

    def find_for_task(self, task_id: str) -> str | None:
        return self.discovered.get(task_id)

    def inspect(
        self,
        container_id: str,
        expected_task_id: str,
    ) -> ContainerSnapshot:
        snapshot = self.snapshots.get(expected_task_id)

        if snapshot is None:
            raise ManagedContainerNotFound(container_id)

        return snapshot


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def executor() -> FakeExecutor:
    return FakeExecutor()


@pytest.fixture
def supervisor(store: FakeStore, executor: FakeExecutor) -> TaskSupervisor:
    return TaskSupervisor(
        store=store,
        executor=executor,
        poll_seconds=0.01,
    )


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "01TASK"
    directory.mkdir()
    return directory


def make_task(
    store: FakeStore,
    *,
    status: TaskStatus,
    task_dir: Path | None = None,
    container_id: str | None = "container-123",
    created_seconds_ago: int = 0,
) -> TaskRecord:
    if task_dir is None:
        task_dir = Path("/srv/open-duck/tasks/01TASK")

    now = datetime.now(timezone.utc)
    task = TaskRecord(
        id="01TASK",
        status=status,
        task="flat_terrain_backlash",
        num_timesteps=10_000,
        num_envs=4096,
        sim2sim_enabled=True,
        container_id=container_id,
        image_ref="registry.example/open-duck@sha256:abc",
        output_dir=task_dir,
        current_step=None,
        latest_reward=None,
        latest_loss=None,
        error=None,
        created_at=now - timedelta(seconds=created_seconds_ago),
        started_at=now if status is TaskStatus.RUNNING else None,
        finished_at=now if status in TERMINAL_STATUSES else None,
    )
    return store.add(task)


def make_queued_task(
    store: FakeStore,
    *,
    container_id: str | None = None,
    created_seconds_ago: int = 0,
) -> TaskRecord:
    return make_task(
        store,
        status=TaskStatus.QUEUED,
        container_id=container_id,
        created_seconds_ago=created_seconds_ago,
    )


def make_running_task(store: FakeStore, task_dir: Path) -> TaskRecord:
    return make_task(
        store,
        status=TaskStatus.RUNNING,
        task_dir=task_dir,
    )


def make_cancelled_task(store: FakeStore, task_dir: Path) -> TaskRecord:
    return make_task(
        store,
        status=TaskStatus.CANCELLED,
        task_dir=task_dir,
    )


def write_nonempty_onnx(task_dir: Path) -> Path:
    onnx_dir = task_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    model = onnx_dir / "policy.onnx"
    model.write_bytes(b"valid-onnx")
    return model


def write_failure(task_dir: Path, message: str) -> None:
    (task_dir / "failure.json").write_text(
        json.dumps({"error": message}),
        encoding="utf-8",
    )


def test_running_container_transitions_queued_task_to_running(
    supervisor,
    store,
    executor,
):
    task = make_queued_task(store, container_id="container-123")
    executor.snapshots[task.id] = ContainerSnapshot(
        "running",
        None,
        b"STEP: 4096 reward: 8.5 reward_std: 0.2\n",
    )

    supervisor.reconcile_once()
    current = store.get(task.id)

    assert current.status is TaskStatus.RUNNING
    assert current.current_step == 4096
    assert current.latest_reward == 8.5


def test_exit_zero_with_onnx_succeeds(
    supervisor,
    store,
    executor,
    task_dir,
):
    task = make_running_task(store, task_dir)
    write_nonempty_onnx(task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 0, b"")

    supervisor.reconcile_once()

    assert store.get(task.id).status is TaskStatus.SUCCEEDED


def test_exit_zero_without_onnx_fails(
    supervisor,
    store,
    executor,
    task_dir,
):
    task = make_running_task(store, task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 0, b"")

    supervisor.reconcile_once()
    current = store.get(task.id)

    assert current.status is TaskStatus.FAILED
    assert "ONNX" in current.error


def test_nonzero_exit_uses_failure_json(
    supervisor,
    store,
    executor,
    task_dir,
):
    task = make_running_task(store, task_dir)
    write_failure(task_dir, "GPU unavailable")
    executor.snapshots[task.id] = ContainerSnapshot("exited", 1, b"trace tail")

    supervisor.reconcile_once()
    current = store.get(task.id)

    assert current.status is TaskStatus.FAILED
    assert current.error == "GPU unavailable"


def test_cancelled_task_stays_cancelled(
    supervisor,
    store,
    executor,
    task_dir,
):
    task = make_cancelled_task(store, task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 137, b"")

    supervisor.reconcile_once()

    assert store.get(task.id).status is TaskStatus.CANCELLED


def test_restart_recovers_labeled_container_for_queued_task(
    supervisor,
    store,
    executor,
):
    task = make_queued_task(store, created_seconds_ago=31)
    executor.discovered[task.id] = "container-123"
    executor.snapshots[task.id] = ContainerSnapshot("running", None, b"")

    supervisor.reconcile_once()
    current = store.get(task.id)

    assert current.container_id == "container-123"
    assert current.status is TaskStatus.RUNNING


def test_missing_managed_container_fails_old_queued_task(
    supervisor,
    store,
):
    task = make_queued_task(store, created_seconds_ago=31)

    supervisor.reconcile_once()
    current = store.get(task.id)

    assert current.status is TaskStatus.FAILED
    assert current.error == "managed training container is missing"
