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
