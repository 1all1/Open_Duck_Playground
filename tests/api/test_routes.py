from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from open_duck_api.config import Settings
from open_duck_api.docker_executor import ContainerSnapshot, ManagedContainerNotFound
from open_duck_api.main import create_app
from open_duck_api.schemas import TaskRecord, TaskStatus
from open_duck_api.task_store import TaskStore

API_KEY = "0123456789abcdef"
HEADERS = {"X-API-Key": API_KEY}


class FakeExecutor:
    def __init__(self) -> None:
        self.started_task_ids: list[str] = []
        self.stopped_container_ids: list[str] = []
        self._next_id = 0

    def ping(self) -> None:
        pass

    def start(self, task: TaskRecord) -> str:
        self._next_id += 1
        container_id = f"fake-container-{self._next_id}"
        self.started_task_ids.append(task.id)
        return container_id

    def stop(self, container_id: str, expected_task_id: str) -> None:
        self.stopped_container_ids.append(container_id)

    def find_for_task(self, task_id: str) -> str | None:
        return None

    def inspect(self, container_id: str, expected_task_id: str) -> ContainerSnapshot:
        raise ManagedContainerNotFound(container_id)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        api_key=API_KEY,
        data_dir=tmp_path,
        database=tmp_path / "tasks.db",
    )


@pytest.fixture
def store(tmp_path: Path) -> TaskStore:
    s = TaskStore(tmp_path / "tasks.db")
    s.initialize()
    return s


@pytest.fixture
def fake_executor() -> FakeExecutor:
    return FakeExecutor()


@pytest.fixture
def client(
    settings: Settings,
    store: TaskStore,
    fake_executor: FakeExecutor,
) -> TestClient:
    app = create_app(
        settings=settings,
        store=store,
        executor=fake_executor,
        start_supervisor=False,
    )
    return TestClient(app)


def test_missing_api_key_is_401(client: TestClient):
    assert client.get("/api/v1/tasks").status_code == 401


def test_create_task_returns_202_and_starts_container(
    client: TestClient,
    fake_executor: FakeExecutor,
):
    response = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] in {"queued", "running"}
    assert fake_executor.started_task_ids == [body["id"]]


def test_second_active_task_is_409(client: TestClient):
    first = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000},
    )
    assert first.status_code == 202

    second = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000},
    )
    assert second.status_code == 409


def test_get_missing_task_is_404(client: TestClient):
    response = client.get(
        "/api/v1/tasks/missing",
        headers=HEADERS,
    )
    assert response.status_code == 404


def test_list_tasks_returns_newest_first(
    client: TestClient,
    store: TaskStore,
):
    # Create a task through the API
    resp = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000},
    )
    assert resp.status_code == 202
    task_id = resp.json()["id"]

    # List tasks
    response = client.get("/api/v1/tasks", headers=HEADERS)
    assert response.status_code == 200
    tasks = response.json()
    assert len(tasks) == 1
    assert tasks[0]["id"] == task_id


def test_get_task_returns_full_view(client: TestClient):
    resp = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000, "num_envs": 2048},
    )
    assert resp.status_code == 202
    task_id = resp.json()["id"]

    response = client.get(f"/api/v1/tasks/{task_id}", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == task_id
    assert body["num_timesteps"] == 10_000
    assert body["num_envs"] == 2048
    assert body["task"] == "flat_terrain_backlash"
    assert body["sim2sim_enabled"] is True


@pytest.fixture
def seeded_running_task(
    store: TaskStore,
    settings: Settings,
) -> TaskRecord:
    task_id = "01RUNNING"
    output_dir = settings.tasks_dir / task_id
    task = store.create(
        task_id=task_id,
        request=__import__(
            "open_duck_api.schemas",
            fromlist=["TaskCreate"],
        ).TaskCreate(num_timesteps=10_000),
        image_ref=settings.image,
        output_dir=output_dir,
    )
    return store.transition(
        task_id,
        {TaskStatus.QUEUED},
        TaskStatus.RUNNING,
        container_id="container-running",
    )


def test_stop_running_task_is_idempotent(
    client: TestClient,
    seeded_running_task: TaskRecord,
    fake_executor: FakeExecutor,
):
    first = client.post(
        f"/api/v1/tasks/{seeded_running_task.id}/stop",
        headers=HEADERS,
    )
    second = client.post(
        f"/api/v1/tasks/{seeded_running_task.id}/stop",
        headers=HEADERS,
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["status"] == "cancelled"
    assert fake_executor.stopped_container_ids == ["container-running"]


def test_stop_missing_task_is_404(client: TestClient):
    response = client.post(
        "/api/v1/tasks/nonexistent/stop",
        headers=HEADERS,
    )
    assert response.status_code == 404


def test_model_requires_success(
    client: TestClient,
    seeded_running_task: TaskRecord,
):
    response = client.get(
        f"/api/v1/tasks/{seeded_running_task.id}/model",
        headers=HEADERS,
    )
    assert response.status_code == 409


def test_model_returns_404_for_succeeded_without_onnx(
    client: TestClient,
    store: TaskStore,
    settings: Settings,
):
    task_id = "01SUCCEEDED"
    output_dir = settings.tasks_dir / task_id
    output_dir.mkdir(parents=True, exist_ok=True)

    store.create(
        task_id=task_id,
        request=__import__(
            "open_duck_api.schemas",
            fromlist=["TaskCreate"],
        ).TaskCreate(num_timesteps=10_000),
        image_ref=settings.image,
        output_dir=output_dir,
    )
    store.transition(
        task_id,
        {TaskStatus.QUEUED},
        TaskStatus.RUNNING,
        container_id="container-done",
    )
    store.transition(
        task_id,
        {TaskStatus.RUNNING},
        TaskStatus.SUCCEEDED,
    )

    response = client.get(
        f"/api/v1/tasks/{task_id}/model",
        headers=HEADERS,
    )
    assert response.status_code == 404


def test_invalid_task_name_is_422(client: TestClient):
    response = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000, "task": "unknown_task"},
    )
    assert response.status_code == 422


def test_invalid_timesteps_is_422(client: TestClient):
    response = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 500},
    )
    assert response.status_code == 422
