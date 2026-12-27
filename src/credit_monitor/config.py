from datetime import date
from pathlib import Path

from pydantic import HttpUrl, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class PublishedDataSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CREDIT_MONITOR_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    reports_directory: Path = Path("reports")
    snapshot_path: Path = Path("data/snapshot/observations.csv")


class Settings(PublishedDataSettings):
    database_url: SecretStr
    collection_start: date = date(2005, 1, 1)
    http_timeout_seconds: PositiveFloat = 30
    http_attempts: PositiveInt = 5


class DashboardSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CREDIT_MONITOR_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    api_url: HttpUrl = HttpUrl("http://localhost:8000")
