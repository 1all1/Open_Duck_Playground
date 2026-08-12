# Open Duck MVP Training API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a single-GPU-CVM FastAPI service that starts one validated Open Duck training container, persists and reports its state, stops it safely, and downloads its ONNX result.

**Architecture:** A systemd-managed FastAPI process uses the local Docker Engine and a SQLite database. Each task receives a host bind-mounted output directory; a background supervisor combines Docker state, structured training log lines, `failure.json`, `manifest.json`, and ONNX files into the API task view. The service listens only on loopback and is reached through an SSH tunnel.

**Tech Stack:** Python 3.10+, FastAPI 0.116.1, Pydantic Settings 2.10.1, Docker SDK 7.1.0, SQLite, Uvicorn 0.35.0, pytest 8.4.1, httpx 0.28.1, systemd.

## Global Constraints

- Use the existing validated training image; do not change `platform/trainer` or rebuild the training image in this feature.
- Default image: `duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d`.
- Allow exactly one active task (`queued` or `running`). A second submission returns HTTP 409.
- Allowed task: `flat_terrain_backlash` only.
- `num_timesteps` range: 1,000 through 300,000,000.
- Optional `num_envs` range: 1 through 4096.
- Container output path: `/opt/training_output`; host task root: `/srv/open-duck/tasks/<task_id>`.
- Externally supported states: `queued`, `running`, `succeeded`, `failed`, `cancelled`.
- Do not add Redis, PostgreSQL, TKE, CFS, CLB, COS, WebSocket, or a Web UI.
- Do not expose port 8000 publicly; bind to `127.0.0.1` and use SSH forwarding.
- Never fabricate progress values. `latest_loss` remains `null` because the validated image does not emit a stable loss field.
- Never modify, stop, or inspect logs from containers without both `open-duck.managed=true` and the matching `open-duck.task-id` label.
- Every implementation task uses test-first development and ends in a focused commit.

---

### Task 1: Record the Delivered V1 Source Baseline

**Files:**
- Track: `.dockerignore`
- Track: `docker/train/**`
- Track: `platform/trainer/**`
- Track: `scripts/**`
- Track: `docs/DELIVERY_REPORT.md`
- Track: `docs/TCR_PUSH_RUNBOOK.md`
- Track: `docs/cpu_smoke_result.txt`

**Interfaces:**
- Consumes: the user-provided ZIP contents already extracted into this repository.
- Produces: a reproducible Git baseline on which API commits can be reviewed independently.

- [ ] **Step 1: Audit the delivered files for ignored caches and secrets**

Run:

```powershell
git status --short
git check-ignore -v platform/trainer/__pycache__/adaptive_train.cpython-313.pyc
rg -n --hidden --glob '!\.git/**' --glob '!*.pyc' '(SECRET_KEY|API_KEY|REPORT_TOKEN|BEGIN (RSA|OPENSSH) PRIVATE KEY)' docker platform scripts docs
```

Expected: the `__pycache__` file is ignored; the secret scan finds only variable names/documentation and no credential value or private key.

- [ ] **Step 2: Stage only the delivered baseline**

```powershell
git add .dockerignore docker/train platform/trainer scripts `
  docs/DELIVERY_REPORT.md docs/TCR_PUSH_RUNBOOK.md docs/cpu_smoke_result.txt
git status --short
```

Expected: no `__pycache__`, `.docker-cache`, credential, checkpoint, ONNX, or environment file is staged.

- [ ] **Step 3: Verify the delivered CPU acceptance evidence remains present**

```powershell
rg -n 'PASS|No broken requirements found' docs/cpu_smoke_result.txt docs/DELIVERY_REPORT.md
git diff --cached --check
```

Expected: acceptance evidence is readable and `git diff --cached --check` emits no error.

- [ ] **Step 4: Commit the baseline**

```powershell
git commit -m "chore: record delivered cloud training baseline"
```

---

### Task 2: Add the API Package, Settings, and HTTP Schemas

**Files:**
- Create: `platform/api/requirements.txt`
- Create: `platform/api/requirements-dev.txt`
- Create: `platform/api/open_duck_api/__init__.py`
- Create: `platform/api/open_duck_api/config.py`
- Create: `platform/api/open_duck_api/schemas.py`
- Create: `tests/api/test_config.py`
- Create: `tests/api/test_schemas.py`

**Interfaces:**
- Consumes: environment variables with the `OPEN_DUCK_` prefix.
- Produces: `Settings`, `TaskStatus`, `TaskCreate`, `TaskRecord`, and `TaskView` used by all later tasks.

- [ ] **Step 1: Add failing settings and schema tests**

Create `tests/api/test_config.py`:

```python
from pathlib import Path

import pytest
from pydantic import ValidationError

from open_duck_api.config import Settings


def test_settings_require_nonempty_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPEN_DUCK_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(data_dir=tmp_path, database=tmp_path / "tasks.db")


def test_settings_create_canonical_paths(tmp_path: Path):
    settings = Settings(
        api_key="0123456789abcdef",
        data_dir=tmp_path,
        database=tmp_path / "tasks.db",
    )
    assert settings.tasks_dir == tmp_path / "tasks"
    assert settings.image.startswith("duckrltcr.tencentcloudcr.com/")
```

Create `tests/api/test_schemas.py`:

```python
import pytest
from pydantic import ValidationError

from open_duck_api.schemas import TaskCreate


def test_task_create_accepts_mvp_parameters():
    request = TaskCreate(num_timesteps=10_000, num_envs=4096)
    assert request.task == "flat_terrain_backlash"
    assert request.sim2sim_enabled is True


@pytest.mark.parametrize("steps", [999, 300_000_001])
def test_task_create_rejects_step_bounds(steps: int):
    with pytest.raises(ValidationError):
        TaskCreate(num_timesteps=steps)


def test_task_create_rejects_unknown_task():
    with pytest.raises(ValidationError):
        TaskCreate(num_timesteps=10_000, task="arbitrary_task")
```

- [ ] **Step 2: Add pinned API dependencies and run the tests to prove they fail**

Create `platform/api/requirements.txt`:

```text
docker==7.1.0
fastapi==0.116.1
pydantic-settings==2.10.1
ulid-py==1.1.0
uvicorn[standard]==0.35.0
```

Create `platform/api/requirements-dev.txt`:

```text
-r requirements.txt
httpx==0.28.1
pytest==8.4.1
```

Run from the repository root:

```powershell

```

Expected: collection fails because `open_duck_api.config` and `open_duck_api.schemas` do not exist.

- [ ] **Step 3: Implement settings and schemas**

Create `platform/api/open_duck_api/config.py`:

```python
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_IMAGE = (
    "duckrltcr.tencentcloudcr.com/open-duck/"
    "open-duck-train-golden_v1.0@"
    "sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPEN_DUCK_", extra="ignore")

    api_key: SecretStr = Field(min_length=16)
    image: str = DEFAULT_IMAGE
    data_dir: Path = Path("/srv/open-duck")
    database: Path = Path("/srv/open-duck/open-duck.db")
    poll_seconds: float = Field(default=2.0, ge=0.25, le=60.0)
    shared_gid: int | None = Field(default=None, ge=1)

    @computed_field
    @property
    def tasks_dir(self) -> Path:
        return self.data_dir / "tasks"


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

Create `platform/api/open_duck_api/schemas.py`:

```python
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ACTIVE_STATUSES = {TaskStatus.QUEUED, TaskStatus.RUNNING}
TERMINAL_STATUSES = {
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
}


class TaskCreate(BaseModel):
    num_timesteps: int = Field(ge=1_000, le=300_000_000)
    task: Literal["flat_terrain_backlash"] = "flat_terrain_backlash"
    num_envs: int | None = Field(default=None, ge=1, le=4096)
    sim2sim_enabled: bool = True


class TaskRecord(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str
    status: TaskStatus
    task: str
    num_timesteps: int
    num_envs: int | None
    sim2sim_enabled: bool
    container_id: str | None
    image_ref: str
    output_dir: Path
    current_step: int | None = None
    latest_reward: float | None = None
    latest_loss: float | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class TaskView(TaskRecord):
    model_config = ConfigDict(arbitrary_types_allowed=True)
```

- [ ] **Step 4: Run tests and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_config.py tests/api/test_schemas.py -v
git add platform/api tests/api/test_config.py tests/api/test_schemas.py
git commit -m "feat: add API settings and task schemas"
```

Expected: all Task 2 tests pass.

---

### Task 3: Implement Transactional SQLite Task Storage

**Files:**
- Create: `platform/api/open_duck_api/task_store.py`
- Create: `tests/api/test_task_store.py`

**Interfaces:**
- Consumes: `TaskCreate`, `TaskRecord`, and `TaskStatus`.
- Produces: `TaskStore.initialize()`, `TaskStore.create()`, `TaskStore.get()`, `TaskStore.list()`, `TaskStore.transition()`, `TaskStore.update_progress()`, plus typed store exceptions.

- [ ] **Step 1: Write failing store tests**

Create `tests/api/test_task_store.py` with these cases:

```python
from pathlib import Path

import pytest

from open_duck_api.schemas import TaskCreate, TaskStatus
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


def create_task(store: TaskStore, task_id: str = "01TASK"):
    return store.create(
        task_id=task_id,
        request=TaskCreate(num_timesteps=10_000),
        image_ref="image@sha256:abc",
        output_dir=Path("/srv/open-duck/tasks") / task_id,
    )


def test_create_get_and_list(store: TaskStore):
    created = create_task(store)
    assert created.status is TaskStatus.QUEUED
    assert store.get(created.id).id == created.id
    assert [item.id for item in store.list()] == [created.id]


def test_database_enforces_one_active_task(store: TaskStore):
    create_task(store, "01FIRST")
    with pytest.raises(ActiveTaskExists):
        create_task(store, "01SECOND")


def test_transition_rejects_terminal_to_running(store: TaskStore):
    create_task(store)
    store.transition("01TASK", {TaskStatus.QUEUED}, TaskStatus.FAILED, error="boom")
    with pytest.raises(InvalidTransition):
        store.transition("01TASK", {TaskStatus.FAILED}, TaskStatus.RUNNING)


def test_update_progress_keeps_loss_nullable(store: TaskStore):
    create_task(store)
    store.update_progress("01TASK", step=4096, reward=12.5)
    task = store.get("01TASK")
    assert task.current_step == 4096
    assert task.latest_reward == 12.5
    assert task.latest_loss is None


def test_missing_task_raises(store: TaskStore):
    with pytest.raises(TaskNotFound):
        store.get("missing")
```

- [ ] **Step 2: Run the store tests to prove they fail**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_task_store.py -v
```

Expected: import fails because `task_store.py` does not exist.

- [ ] **Step 3: Implement the schema and row mapping**

In `task_store.py`, create SQLite connections with `row_factory=sqlite3.Row`,
`PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, and this schema:

```sql
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed','cancelled')),
  task TEXT NOT NULL,
  num_timesteps INTEGER NOT NULL,
  num_envs INTEGER,
  sim2sim_enabled INTEGER NOT NULL,
  container_id TEXT,
  image_ref TEXT NOT NULL,
  output_dir TEXT NOT NULL,
  current_step INTEGER,
  latest_reward REAL,
  latest_loss REAL,
  error TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS tasks_one_active
ON tasks((1)) WHERE status IN ('queued', 'running');
```

Define the public API exactly:

```python
class TaskNotFound(LookupError):
    pass


class ActiveTaskExists(RuntimeError):
    pass


class InvalidTransition(RuntimeError):
    pass
```

Implement these exact `TaskStore` call signatures:

```text
TaskStore(database: Path)
initialize() -> None
create(task_id: str, request: TaskCreate, image_ref: str, output_dir: Path) -> TaskRecord
get(task_id: str) -> TaskRecord
list() -> list[TaskRecord]
transition(task_id: str, allowed_from: set[TaskStatus], new_status: TaskStatus, *, container_id: str | None = None, error: str | None = None) -> TaskRecord
update_progress(task_id: str, *, step: int, reward: float) -> TaskRecord
```

Use `BEGIN IMMEDIATE` for create and transition. Convert the partial unique-index
`sqlite3.IntegrityError` into `ActiveTaskExists`. Set `started_at` on the first
transition to running and `finished_at` on terminal transitions. Reject every
transition out of a terminal state even if the caller includes it in
`allowed_from`.

- [ ] **Step 4: Run tests and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_task_store.py -v
git add platform/api/open_duck_api/task_store.py tests/api/test_task_store.py
git commit -m "feat: persist training tasks in SQLite"
```

---

### Task 4: Implement Artifact Discovery, Log Parsing, and Docker Execution

**Files:**
- Create: `platform/api/open_duck_api/artifacts.py`
- Create: `platform/api/open_duck_api/docker_executor.py`
- Create: `tests/api/test_artifacts.py`
- Create: `tests/api/test_executor.py`

**Interfaces:**
- Consumes: `Settings` and `TaskRecord`.
- Produces: `parse_latest_progress()`, `select_onnx()`, `read_failure()`, `ContainerSnapshot`, and `DockerExecutor`.

- [ ] **Step 1: Write failing artifact and log-parser tests**

Create `tests/api/test_artifacts.py`:

```python
import json
from pathlib import Path

import pytest

from open_duck_api.artifacts import parse_latest_progress, read_failure, select_onnx


def test_parse_latest_structured_step_line():
    logs = b"noise\nSTEP: 2048 reward: 3.5 reward_std: 0.2\nSTEP: 4096 reward: 7.25 reward_std: 0.3\n"
    assert parse_latest_progress(logs) == (4096, 7.25)


def test_parse_progress_ignores_malformed_lines():
    assert parse_latest_progress(b"STEP: broken reward: nope\n") is None


def test_select_onnx_returns_newest_file(tmp_path: Path):
    onnx = tmp_path / "onnx"
    onnx.mkdir()
    first = onnx / "first.onnx"
    second = onnx / "second.onnx"
    first.write_bytes(b"1")
    second.write_bytes(b"2")
    first.touch(1)
    second.touch(2)
    assert select_onnx(tmp_path) == second.resolve()


def test_read_failure_is_bounded_and_human_readable(tmp_path: Path):
    (tmp_path / "failure.json").write_text(
        json.dumps({"error": "CUDA unavailable", "detail": {"traceback": "secret-noise"}}),
        encoding="utf-8",
    )
    assert read_failure(tmp_path) == "CUDA unavailable"
```

- [ ] **Step 2: Write failing Docker executor tests with a fake client**

Create `tests/api/test_executor.py` around a fake `client.containers.run` and
assert the exact contract:

```python
def test_start_sets_gpu_mount_environment_and_labels(executor, queued_task, fake_client):
    container_id = executor.start(queued_task)
    assert container_id == "container-123"
    kwargs = fake_client.containers.last_kwargs
    assert kwargs["image"] == queued_task.image_ref
    assert kwargs["environment"]["TASK_ID"] == queued_task.id
    assert kwargs["environment"]["OUTPUT_DIR"] == "/opt/training_output"
    assert kwargs["labels"] == {
        "open-duck.managed": "true",
        "open-duck.task-id": queued_task.id,
    }
    assert kwargs["volumes"][str(queued_task.output_dir)]["bind"] == "/opt/training_output"
    assert kwargs["detach"] is True
    assert kwargs["auto_remove"] is False
    assert kwargs["network_disabled"] is True
    assert kwargs["device_requests"][0].count == 1


def test_stop_uses_sixty_second_timeout(executor, fake_client):
    executor.stop("container-123")
    assert fake_client.containers.by_id["container-123"].stop_timeout == 60


def test_find_for_task_uses_both_management_labels(executor, fake_client):
    fake_client.containers.filtered_result = [fake_client.containers.by_id["container-123"]]
    assert executor.find_for_task("01TASK") == "container-123"
    assert fake_client.containers.last_filters == {
        "label": ["open-duck.managed=true", "open-duck.task-id=01TASK"]
    }


def test_inspect_rejects_wrong_labels(executor, fake_client):
    fake_client.containers.by_id["other"].labels = {"open-duck.managed": "false"}
    with pytest.raises(PermissionError):
        executor.inspect("other", expected_task_id="01TASK")
```

- [ ] **Step 3: Run the tests to prove they fail**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_artifacts.py tests/api/test_executor.py -v
```

Expected: missing-module failures.

- [ ] **Step 4: Implement artifact helpers**

Use this strict log expression in `artifacts.py`:

```python
STEP_PATTERN = re.compile(
    rb"^STEP:\s+(\d+)\s+reward:\s+([-+0-9.eE]+)\s+reward_std:\s+([-+0-9.eE]+)\s*$",
    re.MULTILINE,
)
```

`parse_latest_progress(logs: bytes) -> tuple[int, float] | None` returns the last
valid match. `select_onnx(task_dir: Path) -> Path | None` resolves candidates
beneath `task_dir/onnx`, rejects zero-length files and any resolved path outside
the task directory, and returns the newest valid file. `read_failure()` reads at
most 64 KiB from `failure.json` and returns only its top-level `error` string,
truncated to 2,000 characters.

- [ ] **Step 5: Implement Docker execution**

Define:

```python
@dataclass(frozen=True)
class ContainerSnapshot:
    status: str
    exit_code: int | None
    logs: bytes
```

Implement these exact `DockerExecutor` call signatures:

```text
DockerExecutor(client: docker.DockerClient, settings: Settings, device_requests: list[DeviceRequest] | None = None)
DockerExecutor.from_env(settings: Settings) -> DockerExecutor
ping() -> None
start(task: TaskRecord) -> str
find_for_task(task_id: str) -> str | None
inspect(container_id: str, expected_task_id: str) -> ContainerSnapshot
stop(container_id: str, expected_task_id: str) -> None
```

Before `containers.run`, create the output directory with mode `0o2770`.
Pass `group_add=[str(settings.shared_gid)]` only when configured. Use
`docker.types.DeviceRequest(count=1, capabilities=[["gpu"]])`. Limit logs with:

```python
log_config={"type": "json-file", "config": {"max-size": "50m", "max-file": "3"}}
```

`inspect()` reloads the container, verifies both labels, reads at most the last
2,000 log lines, and maps Docker's `State.Status` and `State.ExitCode` into
`ContainerSnapshot`. Convert Docker not-found errors to a local
`ManagedContainerNotFound` exception. When `device_requests` is omitted, the
constructor creates one single-GPU `DeviceRequest`; passing an empty list is
allowed only for the deterministic no-GPU integration fixture.

- [ ] **Step 6: Run tests and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_artifacts.py tests/api/test_executor.py -v
git add platform/api/open_duck_api/artifacts.py `
  platform/api/open_duck_api/docker_executor.py `
  tests/api/test_artifacts.py tests/api/test_executor.py
git commit -m "feat: execute and inspect managed training containers"
```

---

### Task 5: Implement the Background Task Supervisor

**Files:**
- Create: `platform/api/open_duck_api/supervisor.py`
- Create: `tests/api/test_supervisor.py`

**Interfaces:**
- Consumes: `TaskStore`, `DockerExecutor`, `parse_latest_progress()`, `select_onnx()`, and `read_failure()`.
- Produces: `TaskSupervisor.reconcile_once()` and `TaskSupervisor.run(stop_event)`.

- [ ] **Step 1: Write failing state-reconciliation tests**

Use fake store and executor objects to cover these exact cases:

```python
def test_running_container_transitions_queued_task_to_running(supervisor, store, executor):
    task = make_queued_task(store, container_id="container-123")
    executor.snapshots[task.id] = ContainerSnapshot("running", None, b"STEP: 4096 reward: 8.5 reward_std: 0.2\n")
    supervisor.reconcile_once()
    current = store.get(task.id)
    assert current.status is TaskStatus.RUNNING
    assert current.current_step == 4096
    assert current.latest_reward == 8.5


def test_exit_zero_with_onnx_succeeds(supervisor, store, executor, task_dir):
    task = make_running_task(store, task_dir)
    write_nonempty_onnx(task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 0, b"")
    supervisor.reconcile_once()
    assert store.get(task.id).status is TaskStatus.SUCCEEDED


def test_exit_zero_without_onnx_fails(supervisor, store, executor, task_dir):
    task = make_running_task(store, task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 0, b"")
    supervisor.reconcile_once()
    assert store.get(task.id).status is TaskStatus.FAILED
    assert "ONNX" in store.get(task.id).error


def test_nonzero_exit_uses_failure_json(supervisor, store, executor, task_dir):
    task = make_running_task(store, task_dir)
    write_failure(task_dir, "GPU unavailable")
    executor.snapshots[task.id] = ContainerSnapshot("exited", 1, b"trace tail")
    supervisor.reconcile_once()
    assert store.get(task.id).error == "GPU unavailable"


def test_cancelled_task_stays_cancelled(supervisor, store, executor, task_dir):
    task = make_cancelled_task(store, task_dir)
    executor.snapshots[task.id] = ContainerSnapshot("exited", 137, b"")
    supervisor.reconcile_once()
    assert store.get(task.id).status is TaskStatus.CANCELLED


def test_restart_recovers_labeled_container_for_queued_task(supervisor, store, executor):
    task = make_queued_task(store, created_seconds_ago=31)
    executor.discovered[task.id] = "container-123"
    executor.snapshots[task.id] = ContainerSnapshot("running", None, b"")
    supervisor.reconcile_once()
    current = store.get(task.id)
    assert current.container_id == "container-123"
    assert current.status is TaskStatus.RUNNING
```

- [ ] **Step 2: Run tests to prove they fail**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_supervisor.py -v
```

- [ ] **Step 3: Implement one reconciliation cycle**

Implement these exact `TaskSupervisor` call signatures:

```text
TaskSupervisor(store: TaskStore, executor: DockerExecutor, poll_seconds: float)
reconcile_once() -> None
run(stop_event: asyncio.Event) -> None (async)
```

Only inspect tasks in `queued` or `running`. Apply progress before state changes.
A queued row without `container_id` is left unchanged for 30 seconds to avoid
racing the create request. After that grace period, call `find_for_task()` and
attach the discovered labeled container; if none exists, fail the task.
Rules:

```text
Docker running + queued       -> running
Docker running + running      -> running
Docker exited 0 + ONNX        -> succeeded
Docker exited 0 + no ONNX     -> failed, "training exited successfully but ONNX is missing"
Docker exited nonzero         -> failed, failure.json error else bounded log tail
managed container missing     -> failed, "managed training container is missing"
cancelled terminal task       -> unchanged
```

`run()` calls `reconcile_once()` through `asyncio.to_thread`, logs exceptions,
and waits with `asyncio.wait_for(stop_event.wait(), timeout=poll_seconds)` so
shutdown is immediate rather than waiting for a sleep.

- [ ] **Step 4: Run tests and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_supervisor.py -v
git add platform/api/open_duck_api/supervisor.py tests/api/test_supervisor.py
git commit -m "feat: reconcile Docker training task state"
```

---

### Task 6: Implement the FastAPI Routes and Lifecycle

**Files:**
- Create: `platform/api/open_duck_api/main.py`
- Create: `tests/api/test_routes.py`

**Interfaces:**
- Consumes: `Settings`, `TaskStore`, `DockerExecutor`, `TaskSupervisor`, schemas, and artifact helpers.
- Produces: `create_app()` and the five public `/api/v1` endpoints.

- [ ] **Step 1: Write failing route tests with injected fakes**

Build the app through an injectable factory:

```python
app = create_app(settings=settings, store=store, executor=fake_executor, start_supervisor=False)
client = TestClient(app)
HEADERS = {"X-API-Key": "0123456789abcdef"}
```

Test the exact behavior:

```python
def test_missing_api_key_is_401(client):
    assert client.get("/api/v1/tasks").status_code == 401


def test_create_task_returns_202_and_starts_container(client, fake_executor):
    response = client.post(
        "/api/v1/tasks",
        headers=HEADERS,
        json={"num_timesteps": 10_000},
    )
    assert response.status_code == 202
    body = response.json()
    assert body["status"] in {"queued", "running"}
    assert fake_executor.started_task_ids == [body["id"]]


def test_second_active_task_is_409(client):
    assert client.post("/api/v1/tasks", headers=HEADERS, json={"num_timesteps": 10_000}).status_code == 202
    assert client.post("/api/v1/tasks", headers=HEADERS, json={"num_timesteps": 10_000}).status_code == 409


def test_get_missing_task_is_404(client):
    assert client.get("/api/v1/tasks/missing", headers=HEADERS).status_code == 404


def test_stop_running_task_is_idempotent(client, seeded_running_task):
    first = client.post(f"/api/v1/tasks/{seeded_running_task.id}/stop", headers=HEADERS)
    second = client.post(f"/api/v1/tasks/{seeded_running_task.id}/stop", headers=HEADERS)
    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["status"] == "cancelled"


def test_model_requires_success(client, seeded_running_task):
    response = client.get(f"/api/v1/tasks/{seeded_running_task.id}/model", headers=HEADERS)
    assert response.status_code == 409
```

- [ ] **Step 2: Run route tests to prove they fail**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_routes.py -v
```

- [ ] **Step 3: Implement authentication and app lifecycle**

Implement constant-time authentication against the app's injected settings:

```python
def require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    expected = request.app.state.settings.api_key.get_secret_value()
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="invalid API key")
```

The exact factory signature is:

```text
create_app(settings: Settings | None = None, store: TaskStore | None = None, executor: DockerExecutor | None = None, *, start_supervisor: bool = True) -> FastAPI
```

The module-level application is constructed with `app = create_app()`.

The factory must not read environment settings at module import. Its lifespan
resolves `settings or get_settings()`, assigns `app.state.settings`, creates data
directories, initializes SQLite, pings Docker, starts one supervisor asyncio
task, and signals/awaits it during shutdown. This keeps `app = create_app()`
importable in tests without production environment variables. Tests with
`start_supervisor=False` skip only the background loop, not initialization.

- [ ] **Step 4: Implement the five public routes**

Use `/api/v1` and the API-key dependency on every router operation:

```text
POST /tasks                 -> 202 TaskView
GET  /tasks                 -> 200 list[TaskView]
GET  /tasks/{task_id}       -> 200 TaskView
POST /tasks/{task_id}/stop  -> 200 TaskView
GET  /tasks/{task_id}/model -> 200 FileResponse
```

Creation order is: generate `str(ulid.new())`, create SQLite queued row, create
the directory, call executor start, then transition `queued -> running` while
storing the returned container ID. If Docker start fails, transition the queued
task to failed and return HTTP 500 with the task ID in the response detail.
Never include a traceback or API key.

For stop: call Docker stop first for an active task, then transition it to
cancelled. If Docker reports that the managed container is already absent,
still mark the task cancelled. Terminal tasks return unchanged.

For model download, use `select_onnx(task.output_dir)`, set media type
`application/octet-stream`, and use the ONNX basename as `filename`.

- [ ] **Step 5: Run the complete unit suite and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api -v
git add platform/api/open_duck_api/main.py tests/api/test_routes.py
git commit -m "feat: expose MVP training task API"
```

---

### Task 7: Add a Deterministic Docker Integration Fixture

**Files:**
- Create: `tests/fixtures/fake-training/Dockerfile`
- Create: `tests/fixtures/fake-training/run.py`
- Create: `tests/api/test_docker_integration.py`
- Create: `pytest.ini`

**Interfaces:**
- Consumes: the real local Docker Engine and `DockerExecutor`.
- Produces: a no-GPU integration gate for mounts, logs, success, failure, and stop.

- [ ] **Step 1: Create the deterministic fake training program**

`run.py` must:

```python
import os
import signal
import sys
import time
from pathlib import Path


output = Path(os.environ["OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)

if os.environ.get("FAKE_MODE") == "fail":
    (output / "failure.json").write_text('{"error":"intentional failure"}', encoding="utf-8")
    raise SystemExit(7)

for step, reward in [(1000, 1.0), (2000, 2.5)]:
    print(f"STEP: {step} reward: {reward} reward_std: 0.1", flush=True)
    time.sleep(0.25)

onnx = output / "onnx"
onnx.mkdir(exist_ok=True)
(onnx / "model.onnx").write_bytes(b"fake-onnx")
```

The Dockerfile uses `python:3.11-slim`, creates UID 1000, copies `run.py`, sets
`OUTPUT_DIR=/opt/training_output`, and runs it as that non-root user.

- [ ] **Step 2: Write a marked integration test**

Add a `docker` marker in `pytest.ini`. The integration test builds
`open-duck-api-test:local`, substitutes that image in `Settings`, sets
`device_requests=[]` through an executor test option, and proves:

```text
success container -> structured logs parsed -> ONNX visible on host
failure container -> exit code 7 -> failure.json readable
slow container    -> stop(timeout=60) returns and container exits
```

- [ ] **Step 3: Run the integration gate**

```powershell
docker build -t open-duck-api-test:local tests/fixtures/fake-training
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api/test_docker_integration.py -m docker -v
```

Expected: all integration cases pass without GPU access.

- [ ] **Step 4: Run all non-GPU tests and commit**

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api -v
git add tests/fixtures tests/api/test_docker_integration.py pytest.ini
git commit -m "test: cover Docker task lifecycle end to end"
```

---

### Task 8: Add GPU CVM Installation, systemd, and Acceptance Assets

**Files:**
- Create: `platform/api/systemd/open-duck-api.service`
- Create: `platform/api/api.env.example`
- Create: `platform/api/install-ubuntu.sh`
- Create: `docs/MVP_API_RUNBOOK.md`
- Create: `docs/postman/Open_Duck_MVP_API.postman_collection.json`

**Interfaces:**
- Consumes: Ubuntu 22.04 GPU CVM, Docker with NVIDIA runtime, pulled golden image, and the completed API package.
- Produces: a repeatable installation, loopback-only service, and four-item MVP acceptance demonstration.

- [ ] **Step 1: Add the systemd unit**

Use this unit contract:

```ini
[Unit]
Description=Open Duck MVP Training API
After=docker.service network-online.target
Requires=docker.service

[Service]
Type=simple
User=open-duck-api
Group=open-duck
SupplementaryGroups=docker
EnvironmentFile=/etc/open-duck/api.env
WorkingDirectory=/opt/open-duck
ExecStart=/opt/open-duck/.venv/bin/uvicorn open_duck_api.main:app --app-dir /opt/open-duck/platform/api --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ReadWritePaths=/srv/open-duck

[Install]
WantedBy=multi-user.target
```

- [ ] **Step 2: Add a noninteractive Ubuntu installer**

`install-ubuntu.sh` must use `set -euo pipefail` and perform these exact actions:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv rsync
getent group open-duck >/dev/null || sudo groupadd --system open-duck
id open-duck-api >/dev/null 2>&1 || sudo useradd --system --gid open-duck --home /nonexistent --shell /usr/sbin/nologin open-duck-api
sudo usermod -aG docker open-duck-api
OPEN_DUCK_GID="$(getent group open-duck | cut -d: -f3)"
sudo install -d -o open-duck-api -g open-duck -m 2770 /srv/open-duck /srv/open-duck/tasks
sudo install -d -o root -g root -m 0755 /opt/open-duck /etc/open-duck
sudo install -d -o root -g root -m 0755 /opt/open-duck/platform/api
sudo rsync -a --delete platform/api/ /opt/open-duck/platform/api/
sudo python3 -m venv /opt/open-duck/.venv
sudo /opt/open-duck/.venv/bin/pip install --requirement /opt/open-duck/platform/api/requirements.txt
sudo install -o root -g root -m 0644 platform/api/systemd/open-duck-api.service /etc/systemd/system/open-duck-api.service
```

The script does not create the API key. It prints the numeric shared group ID
and the exact environment-file command the operator must run next.

- [ ] **Step 3: Add the environment example and runbook**

`api.env.example` contains non-secret defaults:

```text
# Generate with: openssl rand -hex 32
OPEN_DUCK_API_KEY=
OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d
OPEN_DUCK_DATA_DIR=/srv/open-duck
OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db
OPEN_DUCK_POLL_SECONDS=2
# Read with: getent group open-duck | cut -d: -f3
OPEN_DUCK_SHARED_GID=
```

The runbook uses commands, not literal secrets:

```bash
API_KEY="$(openssl rand -hex 32)"
OPEN_DUCK_GID="$(getent group open-duck | cut -d: -f3)"
sudo install -o root -g root -m 0600 /dev/null /etc/open-duck/api.env
sudo sh -c "printf '%s\n' \
  'OPEN_DUCK_API_KEY=${API_KEY}' \
  'OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d' \
  'OPEN_DUCK_DATA_DIR=/srv/open-duck' \
  'OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db' \
  'OPEN_DUCK_POLL_SECONDS=2' \
  'OPEN_DUCK_SHARED_GID=${OPEN_DUCK_GID}' > /etc/open-duck/api.env"
sudo systemctl daemon-reload
sudo systemctl enable --now open-duck-api
sudo systemctl status --no-pager open-duck-api
```

Also document TCR login/pull, `docker image inspect`, `nvidia-smi`, journal
inspection, SQLite backup, graceful task stop, service rollback, and GPU CVM
shutdown after artifacts are copied.

- [ ] **Step 4: Add the Postman collection**

The collection defines variables `base_url=http://127.0.0.1:8000/api/v1`,
`api_key`, and `task_id`, sends `X-API-Key`, captures `task_id` from create, and
contains requests in this order:

```text
1 Create short training task
2 List tasks
3 Get task status
4 Stop task
5 Download model
```

The create request uses `num_timesteps=10000`,
`task=flat_terrain_backlash`, `num_envs=4096`, and
`sim2sim_enabled=true`.

- [ ] **Step 5: Validate deployment files locally**

```powershell
rg -n '0\.0\.0\.0:8000|--host 0\.0\.0\.0|OPEN_DUCK_API_KEY=[0-9a-f]{32,}' platform/api docs/MVP_API_RUNBOOK.md
bash -n platform/api/install-ubuntu.sh
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api -v
```

Expected: the security scan returns no match, shell syntax passes, and all API tests pass.

- [ ] **Step 6: Commit deployment assets**

```powershell
git add platform/api/systemd platform/api/api.env.example `
  platform/api/install-ubuntu.sh docs/MVP_API_RUNBOOK.md docs/postman
git commit -m "docs: add GPU CVM API deployment and acceptance runbook"
```

---

### Task 9: Run the GPU MVP Acceptance Gate

**Files:**
- Modify only if evidence reveals a defect: files introduced in Tasks 2-8.
- Produce outside Git: `/srv/open-duck/tasks/<task_id>/**` runtime artifacts.

**Interfaces:**
- Consumes: deployed API, pulled golden image, V100 GPU CVM, SSH tunnel, and Postman collection.
- Produces: evidence for the four contractual MVP outcomes.

- [ ] **Step 1: Verify the deployed runtime before consuming GPU time**

On the CVM:

```bash
nvidia-smi
docker image inspect "$(grep '^OPEN_DUCK_IMAGE=' /etc/open-duck/api.env | cut -d= -f2-)" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
curl --fail --silent http://127.0.0.1:8000/openapi.json >/dev/null
sudo systemctl is-active open-duck-api
df -h /srv/open-duck
```

Expected: NVIDIA V100 is visible, image is `linux/amd64`, OpenAPI responds,
service is active, and sufficient disk space remains.

- [ ] **Step 2: Establish the SSH tunnel**

On Windows PowerShell, first set the actual instance address without embedding
it in repository files:

```powershell
$GpuCvmIp = Read-Host 'GPU CVM public IPv4'
ssh -L 8000:127.0.0.1:8000 "ubuntu@$GpuCvmIp"
```

Keep the session open during Postman testing.

- [ ] **Step 3: Submit and observe one short GPU task**

Run the Postman create, list, and detail requests. On the CVM, capture evidence:

```bash
docker ps --filter label=open-duck.managed=true
sudo journalctl -u open-duck-api --since '-15 minutes' --no-pager
find /srv/open-duck/tasks -maxdepth 3 -type f -printf '%p %s bytes\n'
```

Expected: one managed container, state progresses from queued/running to a
terminal state, and structured step/reward values appear when the image emits
them.

- [ ] **Step 4: Verify successful output and download**

After success:

```bash
find /srv/open-duck/tasks -path '*/onnx/*.onnx' -type f -size +0c -print
find /srv/open-duck/tasks -name manifest.json -type f -size +0c -print
```

Use the Postman model request and confirm the downloaded ONNX is non-empty.

- [ ] **Step 5: Verify rejection, failure visibility, and stop**

Use Postman to prove:

```text
unknown task name -> HTTP 422, no container created
second active task -> HTTP 409, no second container created
stop active task -> HTTP 200 cancelled; container stops within 60 seconds
```

For failure visibility, start the API temporarily with a known nonexistent
image reference in a separate test environment file; submission must produce a
failed task with a concise Docker-start error and no traceback or credential.
Restore the pinned image setting immediately after this check.

- [ ] **Step 6: Run the final verification suite and record the result**

On the development checkout:

```powershell
$env:PYTHONPATH = "$PWD\platform\api"
.\.venv-api\Scripts\python -m pytest tests/api -v
git status --short
```

On the CVM:

```bash
sudo systemctl is-active open-duck-api
docker ps --filter label=open-duck.managed=true
```

Expected: all tests pass, service is active, and no training container remains
after the acceptance run unless a deliberately retained task is documented.

Do not commit runtime artifacts, API keys, database files, or downloaded models.
