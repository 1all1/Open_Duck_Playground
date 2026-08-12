from pathlib import Path

import pytest

from open_duck_api.schemas import (
    TaskCreate,
    TaskStatus,
)
from open_duck_api.task_store import (
    ActiveTaskExists,
    InvalidTransition,
    TaskNotFound,
    TaskStore,
)


@pytest.fixture
def store(tmp_path: Path) -> TaskStore:
    value = TaskStore(tmp_path / "tasks.db")
    value.initialize()
    return value


def create_task(
    store: TaskStore,
    task_id: str = "01TASK",
):
    return store.create(
        task_id=task_id,
        request=TaskCreate(
            num_timesteps=10_000,
        ),
        image_ref="image@sha256:abc",
        output_dir=(
            Path("/srv/open-duck/tasks")
            / task_id
        ),
    )


def test_create_get_and_list(
    store: TaskStore,
):
    created = create_task(store)

    assert created.status is TaskStatus.QUEUED
    assert store.get(created.id).id == created.id
    assert [
        item.id
        for item in store.list()
    ] == [created.id]


def test_database_enforces_one_active_task(
    store: TaskStore,
):
    create_task(
        store,
        "01FIRST",
    )

    with pytest.raises(ActiveTaskExists):
        create_task(
            store,
            "01SECOND",
        )


def test_transition_rejects_terminal_to_running(
    store: TaskStore,
):
    create_task(store)

    store.transition(
        "01TASK",
        {TaskStatus.QUEUED},
        TaskStatus.FAILED,
        error="boom",
    )

    with pytest.raises(InvalidTransition):
        store.transition(
            "01TASK",
            {TaskStatus.FAILED},
            TaskStatus.RUNNING,
        )


def test_update_progress_keeps_loss_nullable(
    store: TaskStore,
):
    create_task(store)

    store.update_progress(
        "01TASK",
        step=4096,
        reward=12.5,
    )

    task = store.get("01TASK")

    assert task.current_step == 4096
    assert task.latest_reward == 12.5
    assert task.latest_loss is None


def test_missing_task_raises(
    store: TaskStore,
):
    with pytest.raises(TaskNotFound):
        store.get("missing")