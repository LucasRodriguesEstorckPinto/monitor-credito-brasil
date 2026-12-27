from pathlib import Path

import altair as alt
import pandas as pd
import pytest
import vl_convert

from credit_monitor import labels
from credit_monitor.analysis.study import PREDICTORS, TARGET
from credit_monitor.dashboard import charts
from credit_monitor.models.forecasters import HORIZONS
from credit_monitor.reports import read_table

REPORTS = Path(__file__).parents[2] / "reports"


def _render(chart: alt.LayerChart) -> str:
    return str(vl_convert.vegalite_to_svg(chart.to_json()))


@pytest.mark.parametrize("horizon", HORIZONS)
def test_errors_by_model_draws_one_labeled_bar_per_model(horizon: int) -> None:
    accuracy = read_table(REPORTS, "accuracy").query("period == 'main'")

    drawing = _render(charts.errors_by_model(accuracy, horizon, "ridge_indicators"))

    for label in labels.MODELS.values():
        assert label in drawing


def test_forecast_history_draws_the_three_lines() -> None:
    forecasts = read_table(REPORTS, "forecasts").query("horizon == 3")
    forecasts["target_month"] = pd.to_datetime(forecasts["target_month"])

    drawing = _render(charts.forecast_history(forecasts, "ridge_indicators"))

    for label in ("Observado", labels.MODELS["naive"], labels.MODELS["ridge_indicators"]):
        assert label in drawing


@pytest.mark.parametrize("predictor", PREDICTORS)
def test_lag_profile_is_drawn(predictor: str) -> None:
    lags = read_table(REPORTS, "lags").query("scenario == 'main'")
    lags = lags.assign(significant=lags["q_value"] < 0.05)

    assert labels.INDICATORS[predictor] in _render(charts.lag_profile(lags, predictor))


def test_history_is_drawn_with_decimal_commas(panel: pd.DataFrame) -> None:
    months = panel.rename_axis("month").reset_index()

    drawing = _render(charts.history(months, TARGET))

    assert labels.INDICATORS[TARGET] in drawing
    assert "5,0" in drawing
