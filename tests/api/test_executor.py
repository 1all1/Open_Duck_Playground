from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from open_duck_api.docker_executor import DockerExecutor
from open_duck_api.schemas import TaskRecord, TaskStatus


class FakeContainer:
    def __init__(
        self,
        container_id: str,
        labels: dict[str, str],
        *,
        status: str = "running",
        exit_code: int | None = None,
        logs: bytes = b"",
    ) -> None:
        self.id = container_id
        self.labels = labels
        self.stop_timeout: int | None = None
        self._logs = logs

        self.attrs = {
            "Config": {
                "Labels": labels,
            },
            "State": {
                "Status": status,
                "ExitCode": exit_code,
            },
        }

    def reload(self) -> None:
        pass

    def logs(self, *, tail: int) -> bytes:
        assert tail == 2000
        return self._logs

    def stop(self, *, timeout: int) -> None:
        self.stop_timeout = timeout


class FakeContainers:
    def __init__(self) -> None:
        self.last_kwargs: dict | None = None
        self.last_filters: dict | None = None
        self.filtered_result: list[FakeContainer] = []

        self.by_id = {
            "container-123": FakeContainer(
                "container-123",
                {
                    "open-duck.managed": "true",
                    "open-duck.task-id": "01TASK",
                },
            ),
            "other": FakeContainer(
                "other",
                {
                    "open-duck.managed": "true",
                    "open-duck.task-id": "01TASK",
                },
            ),
        }

    def run(self, **kwargs) -> FakeContainer:
        self.last_kwargs = kwargs

        container = self.by_id["container-123"]
        container.labels = kwargs["labels"]
        container.attrs["Config"]["Labels"] = kwargs["labels"]

        return container

    def get(self, container_id: str) -> FakeContainer:
        return self.by_id[container_id]

    def list(
        self,
        *,
        all: bool = False,
        filters: dict | None = None,
    ) -> list[FakeContainer]:
        self.last_filters = filters
        return self.filtered_result


class FakeClient:
    def __init__(self) -> None:
        self.containers = FakeContainers()
        self.ping_called = False

    def ping(self) -> bool:
        self.ping_called = True
        return True


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def executor(fake_client: FakeClient) -> DockerExecutor:
    settings = SimpleNamespace(shared_gid=None)

    return DockerExecutor(
        client=fake_client,
        settings=settings,
    )


@pytest.fixture
def queued_task(tmp_path) -> TaskRecord:
    return TaskRecord(
        id="01TASK",
        status=TaskStatus.QUEUED,
        task="flat_terrain_backlash",
        num_timesteps=10_000,
        num_envs=4096,
        sim2sim_enabled=True,
        container_id=None,
        image_ref="registry.example/open-duck@sha256:abc",
        output_dir=tmp_path / "01TASK",
        current_step=None,
        latest_reward=None,
        latest_loss=None,
        error=None,
        created_at=datetime.now(timezone.utc),
        started_at=None,
        finished_at=None,
    )


def test_start_sets_gpu_mount_environment_and_labels(
    executor,
    queued_task,
    fake_client,
):
    container_id = executor.start(queued_task)

    assert container_id == "container-123"

    kwargs = fake_client.containers.last_kwargs

    assert kwargs is not None
    assert kwargs["image"] == queued_task.image_ref
    assert kwargs["environment"]["TASK_ID"] == queued_task.id
    assert kwargs["environment"]["OUTPUT_DIR"] == "/opt/training_output"

    assert kwargs["labels"] == {
        "open-duck.managed": "true",
        "open-duck.task-id": queued_task.id,
    }

    assert (
        kwargs["volumes"][str(queued_task.output_dir)]["bind"]
        == "/opt/training_output"
    )

    assert kwargs["detach"] is True
    assert kwargs["auto_remove"] is False
    assert kwargs["network_disabled"] is True
    assert kwargs["device_requests"][0].count == 1


def test_stop_uses_sixty_second_timeout(
    executor,
    fake_client,
):
    executor.stop(
        "container-123",
        expected_task_id="01TASK",
    )

    container = fake_client.containers.by_id["container-123"]
    assert container.stop_timeout == 60


def test_find_for_task_uses_both_management_labels(
    executor,
    fake_client,
):
    fake_client.containers.filtered_result = [
        fake_client.containers.by_id["container-123"]
    ]

    assert executor.find_for_task("01TASK") == "container-123"

    assert fake_client.containers.last_filters == {
        "label": [
            "open-duck.managed=true",
            "open-duck.task-id=01TASK",
        ]
    }


def test_inspect_rejects_wrong_labels(
    executor,
    fake_client,
):
    container = fake_client.containers.by_id["other"]

    container.labels = {
        "open-duck.managed": "false",
    }
    container.attrs["Config"]["Labels"] = container.labels

    with pytest.raises(PermissionError):
        executor.inspect(
            "other",
            expected_task_id="01TASK",
        )