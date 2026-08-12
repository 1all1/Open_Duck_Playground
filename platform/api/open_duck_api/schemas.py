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


ACTIVE_STATUSES = {
    TaskStatus.QUEUED,
    TaskStatus.RUNNING,
}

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
    pass