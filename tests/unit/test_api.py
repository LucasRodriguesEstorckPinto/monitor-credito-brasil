from pathlib import Path
from typing import get_args

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from credit_monitor.analysis.study import SCENARIOS
from credit_monitor.api.app import create_app
from credit_monitor.api.schemas import Horizon, Period, ScenarioKey
from credit_monitor.models.evaluation import evaluate
from credit_monitor.models.forecasters import HORIZONS
from credit_monitor.reports import write_tables
from credit_monitor.storage.repository import ObservationRepository

UNREACHABLE = "postgresql+psycopg://user:s3cret@127.0.0.1:1/db"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(ObservationRepository(create_engine(UNREACHABLE)), tmp_path))


def _lag(scenario: str, lag: int, q_value: float) -> dict[str, object]:
    return {
        "predictor": "household_debt",
        "lag": lag,
        "correlation": 0.3,
        "lower": 0.1,
        "upper": 0.5,
        "p_value": 0.001,
        "n": 161,
        "q_value": q_value,
        "scenario": scenario,
    }


def test_lags_are_filtered_by_scenario_and_flag_significance(
    client: TestClient, tmp_path: Path
) -> None:
    rows = [_lag("main", 1, 0.01), _lag("main", 2, 0.4), _lag("free_credit", 1, 0.01)]
    write_tables(tmp_path, {"lags": pd.DataFrame(rows)})

    body = client.get("/lags", params={"scenario": "main"}).json()

    assert [(row["lag"], row["significant"]) for row in body] == [(1, True), (2, False)]


def _accuracy(model: str, gain: float, adjusted: float | None) -> dict[str, object]:
    return {
        "period": "main",
        "horizon": 1,
        "model": model,
        "n": 72,
        "mae": 0.1,
        "rmse": 0.2,
        "gain_over_naive": gain,
        "p_value": adjusted,
        "adjusted_p_value": adjusted,
    }


def test_only_significant_gains_count_as_better_than_naive(
    client: TestClient, tmp_path: Path
) -> None:
    rows = [
        _accuracy("naive", 0, None),
        _accuracy("winner", 0.2, 0.01),
        _accuracy("uncertain", 0.2, 0.4),
        _accuracy("loser", -0.2, 0.01),
    ]
    write_tables(tmp_path, {"accuracy": pd.DataFrame(rows)})

    body = client.get("/accuracy").json()

    assert {row["model"]: row["better_than_naive"] for row in body} == {
        "naive": False,
        "winner": True,
        "uncertain": False,
        "loser": False,
    }
    assert body[0]["adjusted_p_value"] is None


def _forecast(base: str, horizon: int, target: str, actual: float | None) -> dict[str, object]:
    return {
        "base": base,
        "origin": base,
        "horizon": horizon,
        "target_month": target,
        "model": "naive",
        "forecast": 6.1,
        "actual": actual,
    }


def test_forecasts_by_horizon_and_latest(client: TestClient, tmp_path: Path) -> None:
    rows = [
        _forecast("2026-09-01", 1, "2026-10-01", 6.13),
        _forecast("2026-10-01", 1, "2026-11-01", None),
        _forecast("2026-10-01", 3, "2027-01-01", None),
    ]
    write_tables(tmp_path, {"forecasts": pd.DataFrame(rows)})

    by_horizon = client.get("/forecasts", params={"horizon": 1}).json()
    latest = client.get("/forecasts/latest").json()

    assert [row["actual"] for row in by_horizon] == [6.13, None]
    assert [row["target_month"] for row in latest] == ["2026-11-01", "2027-01-01"]


@pytest.mark.parametrize(
    "path",
    ["/lags?scenario=x", "/precedence?scenario=x", "/accuracy?period=x", "/forecasts?horizon=2"],
)
def test_unknown_filters_are_rejected(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 422


def test_missing_reports_explain_how_to_create_them(client: TestClient) -> None:
    response = client.get("/lags")

    assert response.status_code == 503
    assert "credit-monitor analyze" in response.json()["detail"]


@pytest.mark.parametrize("path", ["/health", "/series", "/panel"])
def test_unreachable_database_is_a_503_without_connection_details(
    client: TestClient, path: str
) -> None:
    response = client.get(path)

    assert response.status_code == 503
    assert response.json() == {"detail": "Banco de dados indisponível"}


def test_accepted_filters_match_the_analysis() -> None:
    accuracy = evaluate(
        pd.DataFrame(
            {
                "horizon": 1,
                "target_month": pd.date_range("2019-01-01", "2026-10-01", freq="MS"),
                "model": "naive",
                "forecast": 1.0,
                "actual": 1.5,
            }
        )
    )

    assert get_args(ScenarioKey) == tuple(scenario.key for scenario in SCENARIOS)
    assert set(get_args(Period)) == set(accuracy["period"])
    assert {item.value for item in Horizon} == set(HORIZONS)
