import numpy as np
import pandas as pd
import pytest
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from credit_monitor.analysis.study import PREDICTORS, TARGET
from credit_monitor.models.forecasters import (
    HORIZONS,
    MODELS,
    forecast_from,
    naive,
    ridge,
    sarimax,
    seasonal_naive,
)
from credit_monitor.models.information import InformationSet, origin_date

BASE = pd.Timestamp("2019-06-01")


def test_naive_repeats_the_last_published_value(panel: pd.DataFrame) -> None:
    known = InformationSet(panel).known_at(origin_date(BASE))

    assert naive(known, BASE) == dict.fromkeys(HORIZONS, panel.at[BASE, TARGET])


def test_seasonal_naive_repeats_the_same_month_of_the_previous_year(panel: pd.DataFrame) -> None:
    known = InformationSet(panel).known_at(origin_date(BASE))

    assert seasonal_naive(known, BASE) == {
        horizon: panel.at[BASE + pd.DateOffset(months=horizon - 12), TARGET] for horizon in HORIZONS
    }


def test_naive_uses_an_older_value_when_the_release_is_delayed() -> None:
    index = pd.date_range("2012-01-01", "2022-12-01", freq="MS")
    values = np.arange(len(index), dtype=float)
    delayed = pd.DataFrame(dict.fromkeys([TARGET, *PREDICTORS], values), index)
    base = pd.Timestamp("2022-04-01")

    known = InformationSet(delayed).known_at(origin_date(base))

    assert naive(known, base)[1] == delayed.at[pd.Timestamp("2022-02-01"), TARGET]


@pytest.fixture(scope="module")
def forecasts(panel: pd.DataFrame) -> dict[str, dict[int, float]]:
    return forecast_from(InformationSet(panel), BASE)


def test_every_model_forecasts_every_horizon(forecasts: dict[str, dict[int, float]]) -> None:
    assert set(forecasts) == set(MODELS)
    for by_horizon in forecasts.values():
        assert set(by_horizon) == set(HORIZONS)
        assert np.isfinite(list(by_horizon.values())).all()


def test_changing_unpublished_data_changes_no_forecast(
    panel: pd.DataFrame, forecasts: dict[str, dict[int, float]]
) -> None:
    origin = origin_date(BASE)
    unpublished = InformationSet(panel).known_at(origin).isna() & panel.notna()
    tampered = panel.mask(unpublished, 1e3)
    assert unpublished.any().all()

    assert forecast_from(InformationSet(tampered), BASE) == forecasts


def test_lack_of_convergence_is_not_hidden(
    panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("credit_monitor.models.forecasters.MAX_ITERATIONS", 1)
    known = InformationSet(panel).known_at(origin_date(BASE))

    with pytest.warns(ConvergenceWarning):
        sarimax(known, BASE, with_indicators=False)


def test_only_indicator_models_react_to_published_indicators(
    panel: pd.DataFrame, forecasts: dict[str, dict[int, float]]
) -> None:
    shifted = panel.copy()
    shifted.loc[BASE - pd.DateOffset(months=8) : BASE, list(PREDICTORS)] += 2

    changed = forecast_from(InformationSet(shifted), BASE)

    reacted = {model for model in MODELS if changed[model] != forecasts[model]}
    assert reacted == {"ridge_indicators", "sarimax_indicators"}


def test_ridge_learns_a_predictable_indicator_effect() -> None:
    rng = np.random.default_rng(3)
    index = pd.date_range("2010-01-01", "2021-12-01", freq="MS")
    changes = pd.DataFrame(
        rng.normal(scale=0.1, size=(len(index), len(PREDICTORS))), index, list(PREDICTORS)
    )
    smooth_debt = changes["household_debt"].rolling(3).mean().fillna(0)
    changes["household_debt"] = smooth_debt
    changes[TARGET] = 2 * smooth_debt.shift(4).fillna(0) + rng.normal(scale=0.01, size=len(index))
    simulated = 5 + changes.cumsum()
    information = InformationSet(simulated)

    errors = {"naive": 0.0, "ridge_indicators": 0.0}
    for base in pd.date_range("2018-01-01", "2020-12-01", freq="6MS"):
        _, indicators = ridge(information, base)
        actual = float(simulated[TARGET][base + pd.DateOffset(months=3)])
        known = information.known_at(origin_date(base))
        errors["naive"] += abs(naive(known, base)[3] - actual)
        errors["ridge_indicators"] += abs(indicators[3] - actual)

    assert errors["ridge_indicators"] < 0.7 * errors["naive"]
