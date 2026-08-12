from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import docker
from docker.errors import NotFound
from docker.types import DeviceRequest

from open_duck_api.schemas import TaskRecord

if TYPE_CHECKING:
    from open_duck_api.config import Settings


OUTPUT_CONTAINER_DIR = "/opt/training_output"

MANAGED_LABEL = "open-duck.managed"
TASK_ID_LABEL = "open-duck.task-id"


class ManagedContainerNotFound(LookupError):
    pass


@dataclass(frozen=True)
class ContainerSnapshot:
    status: str
    exit_code: int | None
    logs: bytes


class DockerExecutor:
    def __init__(
        self,
        client: docker.DockerClient,
        settings: Settings | Any,
        device_requests: list[DeviceRequest] | None = None,
    ) -> None:
        self.client = client
        self.settings = settings

        if device_requests is None:
            self.device_requests = [
                DeviceRequest(
                    count=1,
                    capabilities=[["gpu"]],
                )
            ]
        else:
            self.device_requests = device_requests

    @classmethod
    def from_env(
        cls,
        settings: Settings,
    ) -> DockerExecutor:
        return cls(
            client=docker.from_env(),
            settings=settings,
        )

    def ping(self) -> None:
        self.client.ping()

    def start(
        self,
        task: TaskRecord,
        *,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        task.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        task.output_dir.chmod(0o2770)

        environment = {
            "TASK_ID": task.id,
            "OUTPUT_DIR": OUTPUT_CONTAINER_DIR,
            "TASK": task.task,
            "NUM_TIMESTEPS": str(task.num_timesteps),
            "SIM2SIM_ENABLED": (
                "true" if task.sim2sim_enabled else "false"
            ),
        }

        if task.num_envs is not None:
            environment["NUM_ENVS"] = str(task.num_envs)

        if extra_env:
            environment.update(extra_env)

        labels = {
            MANAGED_LABEL: "true",
            TASK_ID_LABEL: task.id,
        }

        run_kwargs: dict[str, Any] = {
            "image": task.image_ref,
            "environment": environment,
            "labels": labels,
            "volumes": {
                str(task.output_dir): {
                    "bind": OUTPUT_CONTAINER_DIR,
                    "mode": "rw",
                }
            },
            "detach": True,
            "auto_remove": False,
            "network_disabled": True,
            "device_requests": self.device_requests,
            "log_config": {
                "type": "json-file",
                "config": {
                    "max-size": "50m",
                    "max-file": "3",
                },
            },
        }

        shared_gid = getattr(
            self.settings,
            "shared_gid",
            None,
        )

        if shared_gid is not None:
            run_kwargs["group_add"] = [str(shared_gid)]

        container = self.client.containers.run(
            **run_kwargs
        )

        return container.id

    def find_for_task(
        self,
        task_id: str,
    ) -> str | None:
        filters = {
            "label": [
                f"{MANAGED_LABEL}=true",
                f"{TASK_ID_LABEL}={task_id}",
            ]
        }

        containers = self.client.containers.list(
            all=True,
            filters=filters,
        )

        for container in containers:
            try:
                self._verify_labels(
                    container,
                    expected_task_id=task_id,
                )
            except PermissionError:
                continue

            return container.id

        return None

    def inspect(
        self,
        container_id: str,
        expected_task_id: str,
    ) -> ContainerSnapshot:
        container = self._get_managed_container(
            container_id,
            expected_task_id,
        )

        container.reload()

        # reload 后再次验证，防止容器状态发生变化。
        self._verify_labels(
            container,
            expected_task_id,
        )

        state = container.attrs.get(
            "State",
            {},
        )

        status = str(
            state.get("Status", "unknown")
        )

        exit_code = state.get("ExitCode")

        if exit_code is not None:
            exit_code = int(exit_code)

        logs = container.logs(
            tail=2000,
        )

        if isinstance(logs, str):
            logs = logs.encode(
                "utf-8",
                errors="replace",
            )

        return ContainerSnapshot(
            status=status,
            exit_code=exit_code,
            logs=logs,
        )

    def stop(
        self,
        container_id: str,
        expected_task_id: str,
    ) -> None:
        container = self._get_managed_container(
            container_id,
            expected_task_id,
        )

        container.stop(
            timeout=60,
        )

    def _get_managed_container(
        self,
        container_id: str,
        expected_task_id: str,
    ):
        try:
            container = self.client.containers.get(
                container_id
            )
        except NotFound as error:
            raise ManagedContainerNotFound(
                container_id
            ) from error

        self._verify_labels(
            container,
            expected_task_id,
        )

        return container

    @staticmethod
    def _verify_labels(
        container,
        expected_task_id: str,
    ) -> None:
        labels = getattr(
            container,
            "labels",
            None,
        )

        if not isinstance(labels, dict):
            labels = (
                container.attrs
                .get("Config", {})
                .get("Labels", {})
            )

        if labels.get(MANAGED_LABEL) != "true":
            raise PermissionError(
                "container is not managed by Open Duck"
            )

        if labels.get(TASK_ID_LABEL) != expected_task_id:
            raise PermissionError(
                "container task label does not match"
            )