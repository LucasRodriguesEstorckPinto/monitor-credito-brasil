import pandas as pd
import pytest

from credit_monitor.analysis.study import TARGET
from credit_monitor.models.backtest import run_backtest
from credit_monitor.models.forecasters import HORIZONS, MODELS, forecast_from
from credit_monitor.models.information import InformationSet

FIRST_TARGET = pd.Timestamp("2021-10-01")


@pytest.fixture(scope="module")
def backtest(panel: pd.DataFrame) -> pd.DataFrame:
    return run_backtest(panel, FIRST_TARGET)


def test_every_target_month_is_forecast_by_every_model_and_horizon(
    backtest: pd.DataFrame,
) -> None:
    scored = backtest.dropna(subset=["actual"])
    scored = scored[scored["target_month"] >= FIRST_TARGET]

    counts = scored.groupby(["model", "horizon"]).size()

    assert len(counts) == len(MODELS) * len(HORIZONS)
    assert (counts == 3).all()


def test_forecasts_are_paired_with_the_month_they_refer_to(
    backtest: pd.DataFrame, panel: pd.DataFrame
) -> None:
    for row in backtest.dropna(subset=["actual"]).to_dict("records"):
        assert row["target_month"] == row["base"] + pd.DateOffset(months=row["horizon"])
        assert row["actual"] == panel.at[row["target_month"], TARGET]


def test_includes_forecasts_for_months_without_data_yet(
    backtest: pd.DataFrame, panel: pd.DataFrame
) -> None:
    latest = backtest[backtest["base"] == panel.index[-1]]
    expected = forecast_from(InformationSet(panel), panel.index[-1])

    assert latest["actual"].isna().all()
    assert latest.set_index(["model", "horizon"])["forecast"].to_dict() == pytest.approx(
        {(model, h): value for model, path in expected.items() for h, value in path.items()}
    )
