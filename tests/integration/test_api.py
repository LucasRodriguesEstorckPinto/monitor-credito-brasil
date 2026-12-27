from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from credit_monitor.api.app import create_app
from credit_monitor.domain.series import CATALOG
from credit_monitor.storage.repository import ObservationRepository

VERSIONED_REPORTS = Path(__file__).parents[2] / "reports"


def test_series_describe_source_and_latest_value(populated_engine: Engine) -> None:
    client = TestClient(create_app(ObservationRepository(populated_engine), VERSIONED_REPORTS))

    body = client.get("/series").json()

    assert [row["key"] for row in body] == [series.key for series in CATALOG]
    expected = ObservationRepository(populated_engine).latest("household_delinquency")[-1]
    assert body[0]["last_month"] == "2026-10-01"
    assert body[0]["last_value"] == float(expected.value)
    assert body[0]["source"] == "Banco Central, SGS 21084"
    assert body[-1]["source"] == "IBGE, SIDRA tabela 6381, variável 4099"


def test_panel_has_one_row_per_month_with_accumulated_inflation(
    populated_engine: Engine,
) -> None:
    client = TestClient(create_app(ObservationRepository(populated_engine), VERSIONED_REPORTS))

    body = client.get("/panel").json()

    assert (body[0]["month"], body[-1]["month"]) == ("2005-01-01", "2026-10-01")
    assert body[0]["ipca_12m"] is None
    monthly = ObservationRepository(populated_engine).latest("ipca_monthly")[-12:]
    growth = 1.0
    for item in monthly:
        growth *= 1 + float(item.value) / 100
    assert body[-1]["ipca_12m"] == pytest.approx((growth - 1) * 100)


def test_health_checks_the_database(engine: Engine) -> None:
    client = TestClient(create_app(ObservationRepository(engine), VERSIONED_REPORTS))

    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/series", "/panel"])
@pytest.mark.parametrize("schema_exists", [True, False])
def test_empty_database_explains_how_to_fill_it(
    engine: Engine, path: str, schema_exists: bool
) -> None:
    if schema_exists:
        ObservationRepository(engine).create_schema()
    client = TestClient(create_app(ObservationRepository(engine), VERSIONED_REPORTS))

    response = client.get(path)

    assert response.status_code == 503
    assert "credit-monitor collect" in response.json()["detail"]


@pytest.mark.parametrize(
    "path", ["/lags", "/precedence", "/accuracy", "/forecasts?horizon=3", "/forecasts/latest"]
)
def test_versioned_reports_satisfy_the_api_contract(engine: Engine, path: str) -> None:
    client = TestClient(create_app(ObservationRepository(engine), VERSIONED_REPORTS))

    response = client.get(path)

    assert response.status_code == 200
    assert response.json()
