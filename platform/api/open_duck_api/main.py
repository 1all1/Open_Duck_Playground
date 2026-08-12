from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import ulid
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse

from open_duck_api.artifacts import select_onnx
from open_duck_api.config import Settings, get_settings
from open_duck_api.docker_executor import DockerExecutor, ManagedContainerNotFound
from open_duck_api.schemas import (
    ACTIVE_STATUSES,
    TERMINAL_STATUSES,
    TaskCreate,
    TaskRecord,
    TaskStatus,
    TaskView,
)
from open_duck_api.supervisor import TaskSupervisor
from open_duck_api.task_store import (
    ActiveTaskExists,
    InvalidTransition,
    TaskNotFound,
    TaskStore,
)

LOGGER = logging.getLogger(__name__)

API_KEY_HEADER = Header(alias="X-API-Key")


def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, API_KEY_HEADER] = None,
) -> None:
    expected = request.app.state.settings.api_key.get_secret_value()
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    store: TaskStore = app.state.store
    executor: Any = app.state.executor

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.tasks_dir.mkdir(parents=True, exist_ok=True)
    store.initialize()

    try:
        executor.ping()
    except Exception:
        LOGGER.warning("Docker ping failed at startup; continuing")

    supervisor_task: asyncio.Task | None = None
    stop_event: asyncio.Event | None = app.state.stop_event

    if app.state.start_supervisor and stop_event is not None:
        supervisor = TaskSupervisor(
            store=store,
            executor=executor,
            poll_seconds=settings.poll_seconds,
        )
        supervisor_task = asyncio.create_task(supervisor.run(stop_event))
        app.state.supervisor = supervisor

    yield

    if stop_event is not None:
        stop_event.set()
    if supervisor_task is not None:
        try:
            await asyncio.wait_for(supervisor_task, timeout=10)
        except TimeoutError:
            supervisor_task.cancel()


def create_app(
    settings: Settings | None = None,
    store: TaskStore | None = None,
    executor: Any = None,
    *,
    start_supervisor: bool = True,
) -> FastAPI:
    app = FastAPI(
        title="Open Duck MVP Training API",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.store = store
    app.state.executor = executor
    app.state.start_supervisor = start_supervisor
    app.state.stop_event = asyncio.Event() if start_supervisor else None
    app.state.supervisor = None

    prefix = "/api/v1"

    @app.post(f"{prefix}/tasks", status_code=202, response_model=TaskView)
    async def create_task(
        request: Request,
        body: TaskCreate,
        _: None = Depends(require_api_key),
    ):
        s: Settings = request.app.state.settings
        st: TaskStore = request.app.state.store
        ex: Any = request.app.state.executor

        task_id = str(ulid.new())
        output_dir = s.tasks_dir / task_id

        try:
            task = st.create(
                task_id=task_id,
                request=body,
                image_ref=s.image,
                output_dir=output_dir,
            )
        except ActiveTaskExists:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="an active task already exists",
            )

        try:
            container_id = ex.start(task)
        except Exception as exc:
            LOGGER.exception("Docker start failed for task %s", task_id)
            try:
                st.transition(
                    task_id,
                    {TaskStatus.QUEUED},
                    TaskStatus.FAILED,
                    error="failed to start training container",
                )
            except Exception:
                LOGGER.exception("Failed to mark task %s as failed", task_id)
            return JSONResponse(
                status_code=500,
                content={"detail": f"failed to start training container", "task_id": task_id},
            )

        try:
            task = st.transition(
                task_id,
                {TaskStatus.QUEUED},
                TaskStatus.RUNNING,
                container_id=container_id,
            )
        except InvalidTransition:
            pass

        return task

    @app.get(f"{prefix}/tasks", response_model=list[TaskView])
    async def list_tasks(
        request: Request,
        _: None = Depends(require_api_key),
    ):
        st: TaskStore = request.app.state.store
        return st.list()

    @app.get(f"{prefix}/tasks/{{task_id}}", response_model=TaskView)
    async def get_task(
        task_id: str,
        request: Request,
        _: None = Depends(require_api_key),
    ):
        st: TaskStore = request.app.state.store
        try:
            return st.get(task_id)
        except TaskNotFound:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="task not found",
            )

    @app.post(f"{prefix}/tasks/{{task_id}}/stop", response_model=TaskView)
    async def stop_task(
        task_id: str,
        request: Request,
        _: None = Depends(require_api_key),
    ):
        st: TaskStore = request.app.state.store
        ex: Any = request.app.state.executor

        try:
            task = st.get(task_id)
        except TaskNotFound:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="task not found",
            )

        if task.status in TERMINAL_STATUSES:
            return task

        if task.container_id is not None:
            try:
                ex.stop(task.container_id, expected_task_id=task_id)
            except ManagedContainerNotFound:
                pass
            except Exception:
                LOGGER.exception("Docker stop failed for task %s", task_id)

        try:
            task = st.transition(
                task_id,
                {TaskStatus.QUEUED, TaskStatus.RUNNING},
                TaskStatus.CANCELLED,
            )
        except InvalidTransition:
            task = st.get(task_id)

        return task

    @app.get(f"{prefix}/tasks/{{task_id}}/model")
    async def download_model(
        task_id: str,
        request: Request,
        _: None = Depends(require_api_key),
    ):
        st: TaskStore = request.app.state.store

        try:
            task = st.get(task_id)
        except TaskNotFound:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="task not found",
            )

        if task.status is not TaskStatus.SUCCEEDED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="task is not succeeded",
            )

        onnx_path = select_onnx(task.output_dir)
        if onnx_path is None:
            LOGGER.error("ONNX missing for succeeded task %s", task_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="model file not found",
            )

        return FileResponse(
            path=str(onnx_path),
            media_type="application/octet-stream",
            filename=onnx_path.name,
        )

    return app


app = create_app()
