from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from open_duck_api.schemas import (
    TERMINAL_STATUSES,
    TaskCreate,
    TaskRecord,
    TaskStatus,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,

    status TEXT NOT NULL
        CHECK (
            status IN (
                'queued',
                'running',
                'succeeded',
                'failed',
                'cancelled'
            )
        ),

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
ON tasks ((1))
WHERE status IN ('queued', 'running');
"""


VALID_TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.QUEUED: {
        TaskStatus.RUNNING,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    },
    TaskStatus.RUNNING: {
        TaskStatus.SUCCEEDED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    },
    TaskStatus.SUCCEEDED: set(),
    TaskStatus.FAILED: set(),
    TaskStatus.CANCELLED: set(),
}


class TaskNotFound(LookupError):
    pass


class ActiveTaskExists(RuntimeError):
    pass


class InvalidTransition(RuntimeError):
    pass


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStore:
    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database,
            timeout=30,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize(self) -> None:
        self.database.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA_SQL)

    def _row_to_record(
        self,
        row: sqlite3.Row,
    ) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            status=TaskStatus(row["status"]),
            task=row["task"],
            num_timesteps=row["num_timesteps"],
            num_envs=row["num_envs"],
            sim2sim_enabled=bool(row["sim2sim_enabled"]),
            container_id=row["container_id"],
            image_ref=row["image_ref"],
            output_dir=Path(row["output_dir"]),
            current_step=row["current_step"],
            latest_reward=row["latest_reward"],
            latest_loss=row["latest_loss"],
            error=row["error"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def create(
        self,
        task_id: str,
        request: TaskCreate,
        image_ref: str,
        output_dir: Path,
    ) -> TaskRecord:
        created_at = _now_iso()

        connection = self._connect()

        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")

                try:
                    connection.execute(
                        """
                        INSERT INTO tasks (
                            id,
                            status,
                            task,
                            num_timesteps,
                            num_envs,
                            sim2sim_enabled,
                            container_id,
                            image_ref,
                            output_dir,
                            current_step,
                            latest_reward,
                            latest_loss,
                            error,
                            created_at,
                            started_at,
                            finished_at
                        )
                        VALUES (
                            ?, ?, ?, ?, ?, ?, NULL, ?, ?,
                            NULL, NULL, NULL, NULL, ?, NULL, NULL
                        )
                        """,
                        (
                            task_id,
                            TaskStatus.QUEUED.value,
                            request.task,
                            request.num_timesteps,
                            request.num_envs,
                            int(request.sim2sim_enabled),
                            image_ref,
                            str(output_dir),
                            created_at,
                        ),
                    )
                except sqlite3.IntegrityError as error:
                    active = connection.execute(
                        """
                        SELECT id
                        FROM tasks
                        WHERE status IN ('queued', 'running')
                        LIMIT 1
                        """
                    ).fetchone()

                    if active is not None:
                        raise ActiveTaskExists(
                            f"active task already exists: {active['id']}"
                        ) from error

                    raise

                row = connection.execute(
                    "SELECT * FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()

                if row is None:
                    raise TaskNotFound(task_id)

                return self._row_to_record(row)
        finally:
            connection.close()

    def get(self, task_id: str) -> TaskRecord:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()

        if row is None:
            raise TaskNotFound(task_id)

        return self._row_to_record(row)

    def list(self) -> list[TaskRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM tasks
                ORDER BY created_at DESC
                """
            ).fetchall()

        return [
            self._row_to_record(row)
            for row in rows
        ]

    def transition(
        self,
        task_id: str,
        allowed_from: set[TaskStatus],
        new_status: TaskStatus,
        *,
        container_id: str | None = None,
        error: str | None = None,
    ) -> TaskRecord:
        connection = self._connect()

        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")

                row = connection.execute(
                    "SELECT * FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()

                if row is None:
                    raise TaskNotFound(task_id)

                current = self._row_to_record(row)

                if current.status in TERMINAL_STATUSES:
                    raise InvalidTransition(
                        f"task {task_id} is already terminal: "
                        f"{current.status.value}"
                    )

                if current.status not in allowed_from:
                    raise InvalidTransition(
                        f"task {task_id} cannot transition from "
                        f"{current.status.value}"
                    )

                if new_status not in VALID_TRANSITIONS[current.status]:
                    raise InvalidTransition(
                        f"invalid transition: "
                        f"{current.status.value} -> {new_status.value}"
                    )

                started_at = current.started_at
                finished_at = current.finished_at

                if (
                    new_status is TaskStatus.RUNNING
                    and started_at is None
                ):
                    started_at = datetime.now(timezone.utc)

                if new_status in TERMINAL_STATUSES:
                    finished_at = datetime.now(timezone.utc)

                new_container_id = (
                    container_id
                    if container_id is not None
                    else current.container_id
                )

                new_error = (
                    error
                    if error is not None
                    else current.error
                )

                connection.execute(
                    """
                    UPDATE tasks
                    SET
                        status = ?,
                        container_id = ?,
                        error = ?,
                        started_at = ?,
                        finished_at = ?
                    WHERE id = ?
                    """,
                    (
                        new_status.value,
                        new_container_id,
                        new_error,
                        (
                            started_at.isoformat()
                            if started_at is not None
                            else None
                        ),
                        (
                            finished_at.isoformat()
                            if finished_at is not None
                            else None
                        ),
                        task_id,
                    ),
                )

                updated = connection.execute(
                    "SELECT * FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()

                if updated is None:
                    raise TaskNotFound(task_id)

                return self._row_to_record(updated)
        finally:
            connection.close()

    def update_progress(
        self,
        task_id: str,
        *,
        step: int,
        reward: float,
    ) -> TaskRecord:
        connection = self._connect()

        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")

                row = connection.execute(
                    "SELECT id FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()

                if row is None:
                    raise TaskNotFound(task_id)

                connection.execute(
                    """
                    UPDATE tasks
                    SET
                        current_step = ?,
                        latest_reward = ?
                    WHERE id = ?
                    """,
                    (
                        int(step),
                        float(reward),
                        task_id,
                    ),
                )

                updated = connection.execute(
                    "SELECT * FROM tasks WHERE id = ?",
                    (task_id,),
                ).fetchone()

                if updated is None:
                    raise TaskNotFound(task_id)

                return self._row_to_record(updated)
        finally:
            connection.close()