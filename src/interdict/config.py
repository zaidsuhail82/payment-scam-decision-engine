"""Runtime settings, read from environment variables prefixed with INTERDICT_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="INTERDICT_", env_file=".env", extra="ignore", populate_by_name=True
    )

    # Hosting platforms usually provide DATABASE_URL; INTERDICT_DATABASE_URL wins if both are set.
    database_url: str = Field(
        "postgresql+psycopg://interdict:interdict@localhost:5432/interdict",
        validation_alias=AliasChoices("INTERDICT_DATABASE_URL", "DATABASE_URL"),
    )
    db_pool_size: int = 10
    artefact_dir: Path = Path("artefacts")
    data_dir: Path = Path("data/sim")
    policy_path: Path = Path("configs/policy.yaml")
    web_dir: Path = Path("web/dist")
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]
    # The public demo turns off endpoints that are expensive to run on a free database plan.
    demo_mode: bool = False

    @field_validator("database_url")
    @classmethod
    def _use_psycopg(cls, url: str) -> str:
        """Accept plain postgres:// links, as copied from a provider's dashboard."""
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
