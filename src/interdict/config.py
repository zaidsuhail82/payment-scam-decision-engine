"""Runtime settings, read from environment variables prefixed with INTERDICT_."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INTERDICT_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://interdict:interdict@localhost:5432/interdict"
    artefact_dir: Path = Path("artefacts")
    data_dir: Path = Path("data/sim")
    policy_path: Path = Path("configs/policy.yaml")
    web_dir: Path = Path("web/dist")
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
