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
