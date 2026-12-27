from datetime import date

import pytest
from pydantic import ValidationError

from credit_monitor.config import Settings

URL = "postgresql+psycopg://user:s3cret@localhost/db"


@pytest.fixture(autouse=True)
def _isolated_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    monkeypatch.chdir(tmp_path_factory.mktemp("without_env_file"))
    monkeypatch.delenv("CREDIT_MONITOR_DATABASE_URL", raising=False)


def test_reads_the_database_url_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDIT_MONITOR_DATABASE_URL", URL)

    settings = Settings()

    assert settings.database_url.get_secret_value() == URL
    assert settings.collection_start == date(2005, 1, 1)


def test_requires_a_database_url() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        Settings()


def test_never_prints_the_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CREDIT_MONITOR_DATABASE_URL", URL)

    assert "s3cret" not in repr(Settings())
