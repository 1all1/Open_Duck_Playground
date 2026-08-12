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
