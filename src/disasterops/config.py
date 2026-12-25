"""Runtime settings, read from ``DISASTEROPS_*`` environment variables or ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DISASTEROPS_", env_file=PROJECT_ROOT / ".env", extra="ignore")

    data_dir: Path = Field(PROJECT_ROOT / "data", description="Raw datasets. Several GB; keep it off synced folders.")
    artifact_dir: Path = Field(PROJECT_ROOT / "artifacts", description="Trained models, metrics and scenario packs.")
    knowledge_dir: Path = PROJECT_ROOT / "knowledge_base"
    benchmark_dir: Path = PROJECT_ROOT / "benchmark"
    web_dist: Path = PROJECT_ROOT / "web" / "dist"

    database_url: str = Field(
        f"sqlite:///{(PROJECT_ROOT / 'disasterops.db').as_posix()}",
        description="SQLAlchemy URL. Use postgresql+psycopg://... for PostGIS.",
    )

    analyst_token: SecretStr | None = None
    commander_token: SecretStr | None = None

    llm_provider: Literal["none", "anthropic", "ollama"] = "none"
    anthropic_model: str = "claude-opus-5-6"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_url: str = "http://127.0.0.1:11434"

    interval_level: float = Field(0.9, gt=0.5, lt=1.0, description="Nominal coverage of reported intervals.")
    min_social_reports: int = Field(5, ge=1, description="Fewer relevant posts than this and the agent abstains.")


@lru_cache
def get_settings() -> Settings:
    return Settings()
