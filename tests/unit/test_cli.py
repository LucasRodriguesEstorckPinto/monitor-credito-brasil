import pytest

from credit_monitor.cli import main


def test_unreachable_database_is_reported_in_one_line_without_the_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["credit-monitor", "collect"])
    monkeypatch.setenv(
        "CREDIT_MONITOR_DATABASE_URL", "postgresql+psycopg://user:s3cret@127.0.0.1:1/db"
    )

    assert main() == 1

    errors = capsys.readouterr().err
    assert errors.startswith("Banco de dados indisponível: ")
    assert len(errors.splitlines()) == 1
    assert "s3cret" not in errors
