import numpy as np
import pandas as pd
import pytest

from credit_monitor.models.evaluation import diebold_mariano, evaluate, indicator_value


def _errors(seed: int, size: int, horizon: int, scale: float = 1.0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(scale=scale, size=size + horizon - 1)
    return np.convolve(noise, np.ones(horizon), mode="valid")


def test_equal_errors_give_no_evidence_of_difference() -> None:
    errors = _errors(1, 72, 1)

    assert diebold_mariano(errors, errors) == 1.0


def test_detects_a_clearly_better_model() -> None:
    assert diebold_mariano(_errors(1, 72, 1, 0.3), _errors(2, 72, 1)) < 0.001


@pytest.mark.parametrize("horizon", [1, 3, 6, 12])
def test_false_positive_rate_with_overlapping_errors(horizon: int) -> None:
    p_values = np.array(
        [
            diebold_mariano(_errors(2 * seed, 72, horizon), _errors(2 * seed + 1, 72, horizon))
            for seed in range(1000)
        ]
    )

    assert (p_values < 0.05).mean() < 0.09


def test_metrics_compare_each_model_with_the_naive_baseline() -> None:
    months = pd.date_range("2019-01-01", periods=72, freq="MS")
    actual = np.random.default_rng(4).normal(size=72)
    frames = [
        pd.DataFrame(
            {"horizon": 1, "target_month": months, "model": model, "forecast": actual + error}
        ).assign(actual=actual)
        for model, error in (("naive", 0.4), ("good", 0.1), ("bad", 0.8))
    ]

    table = evaluate(pd.concat(frames)).query("period == 'main'").set_index("model")

    assert table["mae"].to_dict() == pytest.approx({"naive": 0.4, "good": 0.1, "bad": 0.8})
    assert table["gain_over_naive"].to_dict() == pytest.approx(
        {"naive": 0.0, "good": 0.75, "bad": -1.0}
    )
    assert (table["n"] == 72).all()


def test_periods_split_by_target_month() -> None:
    months = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
    frame = pd.DataFrame(
        {"horizon": 1, "target_month": months, "model": "naive", "forecast": 1.0, "actual": 1.5}
    )

    counts = evaluate(frame).set_index("period")["n"].to_dict()

    assert counts == {"main": 72, "without_pandemic": 50, "after_accounting_change": 22}


def test_indicator_value_compares_each_model_with_its_history_only_twin() -> None:
    months = pd.date_range("2019-01-01", periods=72, freq="MS")
    noise = np.random.default_rng(4).normal(size=72)
    errors = {
        "naive": noise,
        "sarima_history": noise,
        "sarimax_indicators": 2 * noise,
        "ridge_history": noise,
        "ridge_indicators": 0.5 * noise,
    }
    frames = [
        pd.DataFrame(
            {"horizon": 3, "target_month": months, "model": model, "forecast": error, "actual": 0.0}
        )
        for model, error in errors.items()
    ]

    table = indicator_value(pd.concat(frames)).query("period == 'main'").set_index("model")

    assert table["gain"].to_dict() == pytest.approx(
        {"sarimax_indicators": -1.0, "ridge_indicators": 0.5}
    )
    assert (table["adjusted_p_value"] < 0.05).all()
