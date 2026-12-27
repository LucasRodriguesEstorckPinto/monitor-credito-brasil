import numpy as np
import pandas as pd
import pytest

from credit_monitor.analysis.lags import (
    granger_table,
    granger_test,
    lag_table,
    prewhitened_cross_correlation,
)


def _autoregressive(rng: np.random.Generator, size: int, coefficient: float) -> np.ndarray:
    noise = rng.normal(size=size)
    values = np.zeros(size)
    for t in range(1, size):
        values[t] = coefficient * values[t - 1] + noise[t]
    return values


def _planted_lag(seed: int, lag: int, strength: float = 1.0, size: int = 170) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    predictor = _autoregressive(rng, size + lag, 0.6)
    target = strength * predictor[:size] + rng.normal(size=size)
    index = pd.date_range("2010-01-01", periods=size, freq="MS")
    return pd.DataFrame({"target": target, "predictor": predictor[lag:]}, index=index)


def _independent(seed: int, size: int = 170) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2010-01-01", periods=size, freq="MS")
    return pd.DataFrame(
        {
            "target": _autoregressive(rng, size, 0.8),
            "predictor": _autoregressive(rng, size, 0.8),
        },
        index=index,
    )


def test_finds_the_planted_lag() -> None:
    frame = _planted_lag(seed=1, lag=6)

    table = prewhitened_cross_correlation(frame["target"], frame["predictor"], max_lag=24)

    assert table["lag"].tolist() == list(range(25))
    strongest = table.sort_values("correlation", key=abs).iloc[-1]
    assert strongest["lag"] == 6
    assert strongest["correlation"] > 0
    assert strongest["lower"] < strongest["correlation"] < strongest["upper"]
    assert strongest["p_value"] < 0.001


def test_correlation_matches_the_theoretical_value_on_average() -> None:
    strength, coefficient = 0.5, 0.6
    expected = strength / np.sqrt(strength**2 + 1 + coefficient**2)

    correlations = [
        prewhitened_cross_correlation(frame["target"], frame["predictor"], max_lag=6)[
            "correlation"
        ].iloc[6]
        for frame in (_planted_lag(seed, lag=6, strength=strength) for seed in range(40))
    ]

    assert abs(np.mean(correlations) - expected) < 0.04


def test_lag_zero_uses_every_shared_month_and_each_lag_loses_one() -> None:
    frame = _planted_lag(seed=1, lag=6)

    table = prewhitened_cross_correlation(frame["target"], frame["predictor"], max_lag=3)

    assert table["n"].diff().dropna().tolist() == [-1, -1, -1]


def test_false_positive_rate_is_close_to_nominal_for_persistent_series() -> None:
    p_values = np.concatenate(
        [
            prewhitened_cross_correlation(f["target"], f["predictor"], max_lag=12)["p_value"]
            for f in (_independent(seed) for seed in range(60))
        ]
    )

    assert 0.02 < (p_values < 0.05).mean() < 0.08


def test_excluded_months_do_not_contribute() -> None:
    frame = _planted_lag(seed=1, lag=6)
    excluded = pd.date_range("2015-01-01", "2016-12-01", freq="MS")
    corrupted = frame.copy()
    corrupted.loc[excluded[0], "target"] = 1e6

    clean, spoiled = (
        prewhitened_cross_correlation(
            data["target"], data["predictor"], max_lag=3, excluded=excluded
        )
        for data in (frame, corrupted)
    )

    pd.testing.assert_frame_equal(clean, spoiled)


def test_lag_table_corrects_across_all_predictors_and_lags() -> None:
    frame = _planted_lag(seed=1, lag=6)
    frame["unrelated"] = _independent(seed=3)["predictor"].to_numpy()

    table = lag_table(frame, "target", ["predictor", "unrelated"], max_lag=24)

    assert len(table) == 50
    assert (table["q_value"] >= table["p_value"]).all()
    significant = table[table["q_value"] < 0.05]
    assert (significant["predictor"] == "predictor").all()
    assert 6 in significant["lag"].tolist()


def test_granger_detects_precedence_only_in_the_right_direction() -> None:
    frame = _planted_lag(seed=1, lag=1)

    forward = granger_table(frame, "target", ["predictor"], max_order=12)
    backward = granger_table(frame, "predictor", ["target"], max_order=12)

    assert forward["p_value"].item() < 0.001
    assert forward["cumulative_effect"].item() > 0
    assert backward["p_value"].item() > 0.05


def test_granger_adjusts_for_the_number_of_predictors() -> None:
    frame = _planted_lag(seed=1, lag=2)
    frame["unrelated"] = _independent(seed=3)["predictor"].to_numpy()

    table = granger_table(frame, "target", ["predictor", "unrelated"], max_order=6)

    assert (table["adjusted_p_value"] >= table["p_value"]).all()


def test_granger_ignores_excluded_months() -> None:
    frame = _planted_lag(seed=1, lag=2)
    excluded = pd.date_range("2015-01-01", "2016-12-01", freq="MS")
    corrupted = frame.copy()
    corrupted.loc[excluded[0], "target"] = 1e6

    clean, spoiled = (
        granger_table(data, "target", ["predictor"], max_order=6, excluded=excluded)
        for data in (frame, corrupted)
    )

    pd.testing.assert_frame_equal(clean, spoiled)


@pytest.mark.parametrize("volatility", [1, 6])
def test_granger_false_positive_rate_is_close_to_nominal(volatility: int) -> None:
    p_values = []
    for seed in range(150):
        frame = _independent(seed)
        frame.iloc[100:115] *= volatility
        p_values.append(granger_test(frame, "target", "predictor", max_order=12).p_value)

    assert (np.array(p_values) < 0.05).mean() < 0.09
