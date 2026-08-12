# Open Duck MVP Training API Design

Status: approved in conversation on 2026-08-12

## 1. Goal

Build the smallest trial-ready API around the already validated Open Duck
training image. A caller must be able to start one cloud GPU training task,
inspect its status and latest result, stop it, and download its ONNX output.

The API and the Docker training workload run on the same Tencent Cloud GPU CVM.
This version proves the MVP loop; it is not a general-purpose training platform.

## 2. Scope

### Included

- API-key-protected HTTP API.
- Submit a training task with a small allowlist of parameters.
- Run the existing training image through the local Docker Engine.
- Allow at most one active training task.
- Persist task metadata and state in SQLite.
- Reconcile task state with Docker after an API restart.
- Return current progress and a concise failure reason.
- Stop a running task with a 60-second graceful timeout.
- Download the generated ONNX model.
- Unit, Docker integration, and short GPU acceptance tests.

### Excluded

- Redis, PostgreSQL, TKE, CFS, CLB, and COS.
- A Web UI, WebSocket progress streaming, and browser simulation.
- Multi-task queues, priorities, retries, and concurrency greater than one.
- A user, role, organization, or multi-tenant permission system.
- Arbitrary reward configuration or arbitrary algorithms.
- Public Internet exposure of the API, TLS termination, and production HA.

## 3. Deployment Architecture

The GPU CVM hosts three logical components:

1. `open-duck-api.service`: a FastAPI process managed by systemd.
2. The local Docker Engine: starts and stops the training container.
3. `/srv/open-duck`: stores SQLite data and per-task artifacts.

The API binds to `127.0.0.1:8000`. A trial user reaches it through an SSH
local-forwarding tunnel:

```powershell
ssh -L 8000:127.0.0.1:8000 ubuntu@<GPU_CVM_PUBLIC_IP>
```

Postman then calls `http://127.0.0.1:8000/api/v1`. Port 8000 remains closed in
the Tencent Cloud security group.

## 4. Source Layout

The existing `platform/trainer` package remains the training-container adapter.
The API is added as a separate package:

```text
platform/api/
  __init__.py
  main.py             FastAPI construction and lifecycle hooks
  config.py           Environment-backed settings
  schemas.py          Request and response models
  task_store.py       SQLite schema and transactional task access
  docker_executor.py  Docker create/start/inspect/stop operations
  supervisor.py       Docker-to-SQLite reconciliation and progress refresh
  artifacts.py        Safe artifact discovery and ONNX selection

tests/api/
  test_routes.py
  test_task_store.py
  test_executor.py
  test_supervisor.py
```

Each module has one responsibility. HTTP handlers do not construct Docker
commands or issue SQL directly.

## 5. Training Image Contract

The image reference is configured through `OPEN_DUCK_IMAGE`. Deployment pins
the already delivered image digest rather than relying only on a mutable tag:

```text
duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d
```

For task `<task_id>`, the executor creates:

```text
/srv/open-duck/tasks/<task_id>/
```

and mounts it read-write at `/opt/training_output` in the training container.
The container receives this allowlisted environment:

```text
TASK_ID=<task_id>
TASK=<task>
NUM_TIMESTEPS=<num_timesteps>
NUM_ENVS=<num_envs, when supplied>
OUTPUT_DIR=/opt/training_output
SIM2SIM_ENABLED=0|1
```

The container is labeled:

```text
open-duck.managed=true
open-duck.task-id=<task_id>
```

The API only discovers or mutates containers with both labels. It never stops
unrelated Docker workloads.

## 6. HTTP API

Every endpoint requires `X-API-Key`. The key is compared with the configured
secret using a constant-time comparison.

### `POST /api/v1/tasks`

Request:

```json
{
  "num_timesteps": 10000,
  "task": "flat_terrain_backlash",
  "num_envs": 4096,
  "sim2sim_enabled": true
}
```

Validation:

- `num_timesteps`: integer from 1,000 through 300,000,000.
- `task`: initially only `flat_terrain_backlash`.
- `num_envs`: optional integer from 1 through 4096.
- `sim2sim_enabled`: Boolean, default `true`.

If another task is `queued` or `running`, return `409 Conflict`. Otherwise,
create a ULID task identifier, insert a `queued` row, create the output
directory, and start the container. Return `202 Accepted` with the task ID and
current state.

### `GET /api/v1/tasks`

Return tasks newest first. Each item includes identity, input parameters,
status, timestamps, latest progress, and error summary.

### `GET /api/v1/tasks/{task_id}`

Return the full task view. While running, include the latest available `step`,
`reward`, and `loss`. Missing progress values are `null`, not fabricated zeros.

### `POST /api/v1/tasks/{task_id}/stop`

For a queued or running task, call Docker stop with a 60-second timeout and set
the state to `cancelled`. Repeating the operation on a terminal task is
idempotent and returns its existing state.

### `GET /api/v1/tasks/{task_id}/model`

Return the selected `.onnx` file only when the task is `succeeded`. If training
is incomplete, return `409 Conflict`; if no ONNX exists after success, return
`404 Not Found` and record the artifact inconsistency in logs.

## 7. Persistence

SQLite lives at `/srv/open-duck/open-duck.db`, uses WAL mode, foreign keys, and
explicit transactions. The `tasks` table contains:

```text
id TEXT PRIMARY KEY
status TEXT NOT NULL
task TEXT NOT NULL
num_timesteps INTEGER NOT NULL
num_envs INTEGER NULL
sim2sim_enabled INTEGER NOT NULL
container_id TEXT NULL
image_ref TEXT NOT NULL
output_dir TEXT NOT NULL
current_step INTEGER NULL
latest_reward REAL NULL
latest_loss REAL NULL
error TEXT NULL
created_at TEXT NOT NULL
started_at TEXT NULL
finished_at TEXT NULL
```

Allowed states are `queued`, `running`, `succeeded`, `failed`, and `cancelled`.
Allowed transitions are:

```text
queued -> running | failed | cancelled
running -> succeeded | failed | cancelled
```

Terminal states never transition again.

## 8. Supervision and Recovery

The supervisor runs once at API startup and periodically afterward. It:

1. Lists Docker containers with the two management labels.
2. Matches each container to its SQLite task.
3. Changes `queued` to `running` when Docker reports a running container.
4. Changes a running task to `succeeded` only when the container exits with
   code zero and a valid ONNX file is present.
5. Changes a task to `failed` for non-zero exit, missing containers, or missing
   required outputs, and stores a concise error plus the container log tail.
6. Refreshes progress by parsing the image's existing structured log line
   (`STEP: <n> reward: <value> reward_std: <value>`). Final artifacts and
   failures are read from `manifest.json` and `failure.json`.

Malformed or unrelated log lines never crash the supervisor. The last valid
progress remains available and parsing failures are logged. `latest_loss`
remains `null` because the validated image does not currently emit a stable
loss field; the API never invents one.

## 9. Security and Operational Constraints

- API traffic stays on loopback and is accessed through SSH forwarding.
- Only TCP 22 is open in the security group, preferably limited to the
  operator's current public IP.
- The API key is stored in `/etc/open-duck/api.env` with mode `0600` and is not
  logged.
- Artifact paths are resolved beneath the task directory; user-supplied paths
  are never accepted.
- The systemd service account may access Docker and `/srv/open-duck`, but is not
  used for interactive login.
- Docker log rotation is configured for every training container.
- The API never shuts down or destroys the GPU CVM.

## 10. Configuration

`/etc/open-duck/api.env` defines:

```text
OPEN_DUCK_API_KEY=<secret>
OPEN_DUCK_IMAGE=<pinned TCR image reference>
OPEN_DUCK_DATA_DIR=/srv/open-duck
OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db
OPEN_DUCK_POLL_SECONDS=2
```

The service fails fast at startup if the API key is empty, paths cannot be
created, SQLite cannot be opened, or Docker is unavailable.

## 11. Verification

### Unit tests

- Request validation and API-key rejection.
- SQLite insert, list, lookup, state transitions, and one-active-task guard.
- Docker configuration, labels, mount, environment, and stop timeout using a
  fake Docker client.
- Supervisor handling of running, successful, failed, cancelled, missing, and
  malformed-log cases, including parsing the existing `STEP` line.
- Safe ONNX selection and directory traversal rejection.

### Docker integration tests

Use a deterministic fake training image to exercise container start, progress
files, success, failure, stop, and API restart reconciliation without consuming
GPU time.

### GPU acceptance

Submit one short task through the API using the validated golden image and
prove:

1. `POST /tasks` returns a task ID.
2. Status changes from `queued` to `running`.
3. Progress values become visible when emitted by training.
4. The task produces a checkpoint and ONNX model.
5. `GET /model` downloads the generated ONNX.
6. An invalid task request is rejected before container creation.
7. A deliberately failing container reports `failed` with a concise reason.
8. The stop endpoint ends a running container within the configured timeout.

## 12. MVP Acceptance

The MVP is complete when a Postman collection demonstrates these four agreed
outcomes on the trial GPU CVM:

- start a training task through the API;
- inspect training task status;
- inspect training results;
- download the model output file.

Anything outside those outcomes remains a later phase.
