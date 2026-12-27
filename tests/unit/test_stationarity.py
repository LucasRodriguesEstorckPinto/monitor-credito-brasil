import numpy as np
import pandas as pd
import pytest

from credit_monitor.analysis.stationarity import Verdict, assess_stationarity

INDEX = pd.date_range("2005-01-01", periods=240, freq="MS")
NOISE = np.random.default_rng(7).normal(size=240)


def test_white_noise_is_stationary() -> None:
    assert assess_stationarity(pd.Series(NOISE, INDEX)).verdict is Verdict.STATIONARY


def test_random_walk_has_a_unit_root() -> None:
    assert assess_stationarity(pd.Series(NOISE.cumsum(), INDEX)).verdict is Verdict.UNIT_ROOT


@pytest.mark.parametrize(
    ("adf_p", "kpss_p", "verdict"),
    [
        (0.01, 0.10, Verdict.STATIONARY),
        (0.30, 0.01, Verdict.UNIT_ROOT),
        (0.01, 0.01, Verdict.INCONCLUSIVE),
        (0.30, 0.10, Verdict.INCONCLUSIVE),
    ],
)
def test_requires_both_tests_to_agree(adf_p: float, kpss_p: float, verdict: Verdict) -> None:
    assert Verdict.from_p_values(adf_p, kpss_p) is verdict


def test_ignores_missing_edges() -> None:
    series = pd.Series(NOISE, INDEX)
    padded = series.reindex(pd.date_range("2004-01-01", periods=264, freq="MS"))

    assert assess_stationarity(padded) == assess_stationarity(series)
