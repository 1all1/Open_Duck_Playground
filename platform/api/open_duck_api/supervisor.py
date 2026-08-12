from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from open_duck_api.artifacts import (
    parse_latest_progress,
    read_failure,
    select_onnx,
)
from open_duck_api.docker_executor import (
    DockerExecutor,
    ManagedContainerNotFound,
)
from open_duck_api.schemas import ACTIVE_STATUSES, TaskRecord, TaskStatus
from open_duck_api.task_store import TaskStore


LOGGER = logging.getLogger(__name__)

CONTAINER_GRACE_SECONDS = 30
MISSING_CONTAINER_ERROR = "managed training container is missing"
MISSING_ONNX_ERROR = "training exited successfully but ONNX is missing"


class TaskSupervisor:
    def __init__(
        self,
        store: TaskStore,
        executor: DockerExecutor,
        poll_seconds: float,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than zero")

        self.store = store
        self.executor = executor
        self.poll_seconds = poll_seconds

    def reconcile_once(self) -> None:
        for task in self.store.list():
            if task.status not in ACTIVE_STATUSES:
                continue

            self._reconcile_task(task)

    def _reconcile_task(self, task: TaskRecord) -> None:
        container_id = task.container_id

        if container_id is None:
            if task.status is not TaskStatus.QUEUED:
                self._fail_missing_container(task)
                return

            if self._task_age_seconds(task) < CONTAINER_GRACE_SECONDS:
                return

            container_id = self.executor.find_for_task(task.id)

            if container_id is None:
                self._fail_missing_container(task)
                return

        try:
            snapshot = self.executor.inspect(
                container_id,
                expected_task_id=task.id,
            )
        except ManagedContainerNotFound:
            self._fail_missing_container(task)
            return

        progress = parse_latest_progress(snapshot.logs)

        if progress is not None:
            step, reward = progress
            task = self.store.update_progress(
                task.id,
                step=step,
                reward=reward,
            )

        if snapshot.status == "running":
            if task.status is TaskStatus.QUEUED:
                self.store.transition(
                    task.id,
                    {TaskStatus.QUEUED},
                    TaskStatus.RUNNING,
                    container_id=container_id,
                )

            return

        if snapshot.status != "exited":
            return

        if task.status is TaskStatus.QUEUED:
            task = self.store.transition(
                task.id,
                {TaskStatus.QUEUED},
                TaskStatus.RUNNING,
                container_id=container_id,
            )

        if snapshot.exit_code == 0:
            self._handle_successful_exit(task)
            return

        self._handle_failed_exit(
            task,
            exit_code=snapshot.exit_code,
            logs=snapshot.logs,
        )

    def _handle_successful_exit(self, task: TaskRecord) -> None:
        if select_onnx(task.output_dir) is None:
            self.store.transition(
                task.id,
                {TaskStatus.RUNNING},
                TaskStatus.FAILED,
                error=MISSING_ONNX_ERROR,
            )
            return

        self.store.transition(
            task.id,
            {TaskStatus.RUNNING},
            TaskStatus.SUCCEEDED,
        )

    def _handle_failed_exit(
        self,
        task: TaskRecord,
        *,
        exit_code: int | None,
        logs: bytes,
    ) -> None:
        error = read_failure(task.output_dir)

        if error is None:
            error = self._bounded_log_error(logs)

        if error is None:
            code = str(exit_code) if exit_code is not None else "unknown"
            error = f"training container exited with code {code}"

        self.store.transition(
            task.id,
            {TaskStatus.RUNNING},
            TaskStatus.FAILED,
            error=error,
        )

    def _fail_missing_container(self, task: TaskRecord) -> None:
        self.store.transition(
            task.id,
            {TaskStatus.QUEUED, TaskStatus.RUNNING},
            TaskStatus.FAILED,
            error=MISSING_CONTAINER_ERROR,
        )

    @staticmethod
    def _task_age_seconds(task: TaskRecord) -> float:
        created_at = task.created_at

        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)

        return max(
            0.0,
            (datetime.now(timezone.utc) - created_at).total_seconds(),
        )

    @staticmethod
    def _bounded_log_error(logs: bytes) -> str | None:
        if not logs:
            return None

        text = logs.decode("utf-8", errors="replace").strip()

        if not text:
            return None

        return text[-2000:]

    async def run(self, stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.to_thread(self.reconcile_once)
            except Exception:
                LOGGER.exception("task reconciliation failed")

            if stop_event.is_set():
                break

            try:
                await asyncio.wait_for(
                    stop_event.wait(),
                    timeout=self.poll_seconds,
                )
            except TimeoutError:
                pass
