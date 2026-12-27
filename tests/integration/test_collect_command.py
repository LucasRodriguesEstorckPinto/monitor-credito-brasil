import httpx
import pytest
from sqlalchemy import Engine

from credit_monitor.cli import run_collection
from credit_monitor.config import Settings
from credit_monitor.domain.series import CATALOG
from credit_monitor.storage.repository import ObservationRepository

SETTINGS = Settings(database_url="postgresql://unused", http_attempts=1)


def _official_apis(request: httpx.Request) -> httpx.Response:
    if request.url.host == "api.bcb.gov.br":
        return httpx.Response(200, json=[{"data": "01/03/2012", "valor": "5.41"}])
    return httpx.Response(200, json=[{"D3C": "201203", "V": "8.0"}])


def _central_bank_down(request: httpx.Request) -> httpx.Response:
    if request.url.host == "api.bcb.gov.br":
        return httpx.Response(503)
    return _official_apis(request)


def test_collects_every_series_and_a_second_run_changes_nothing(
    engine: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    http = httpx.Client(transport=httpx.MockTransport(_official_apis))

    assert run_collection(SETTINGS, engine, http) == 0
    assert capsys.readouterr().out.count("1 novas, 0 revisadas, 0 inalteradas") == len(CATALOG)
    assert run_collection(SETTINGS, engine, http) == 0
    assert capsys.readouterr().out.count("0 novas, 0 revisadas, 1 inalteradas") == len(CATALOG)


def test_exits_with_error_and_names_the_failing_series_but_keeps_the_rest(
    engine: Engine, capsys: pytest.CaptureFixture[str]
) -> None:
    http = httpx.Client(transport=httpx.MockTransport(_central_bank_down))

    assert run_collection(SETTINGS, engine, http) == 1

    errors = capsys.readouterr().err
    assert "household_delinquency" in errors
    assert "503" in errors
    assert len(ObservationRepository(engine).latest("ipca_monthly")) == 1
