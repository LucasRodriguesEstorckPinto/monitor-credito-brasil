from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from credit_monitor.analysis.panel import build_panel, deseasonalized_changes
from credit_monitor.domain.series import Observation


def _monthly(start: str, values: list[str]) -> list[Observation]:
    months = pd.date_range(start, periods=len(values), freq="MS")
    return [Observation(m.date(), Decimal(v)) for m, v in zip(months, values, strict=True)]


def test_aligns_series_by_month_and_keeps_missing_edges() -> None:
    panel = build_panel(
        {"a": _monthly("2024-01-01", ["1", "2", "3"]), "b": _monthly("2024-02-01", ["5", "6"])}
    )

    assert list(panel.index) == list(pd.date_range("2024-01-01", periods=3, freq="MS"))
    assert panel["a"].tolist() == [1.0, 2.0, 3.0]
    assert pd.DatetimeIndex(panel.index).freqstr == "MS"
    assert np.isnan(panel["b"].iloc[0])
    assert panel["b"].tolist()[1:] == [5.0, 6.0]


def test_rejects_a_series_with_a_missing_month() -> None:
    gap = [
        Observation(date(2024, 1, 1), Decimal(1)),
        Observation(date(2024, 3, 1), Decimal(1)),
    ]

    with pytest.raises(ValueError, match="a: meses ausentes"):
        build_panel({"a": gap})


def test_replaces_monthly_inflation_with_twelve_month_compounding() -> None:
    panel = build_panel({"ipca_monthly": _monthly("2024-01-01", ["1.0"] * 13)})

    assert list(panel.columns) == ["ipca_12m"]
    assert panel["ipca_12m"].isna().sum() == 11
    assert panel["ipca_12m"].iloc[-1] == pytest.approx((1.01**12 - 1) * 100)


def test_changes_have_no_repeating_calendar_pattern() -> None:
    index = pd.date_range("2015-01-01", periods=72, freq="MS")
    trend = np.arange(72) * 0.5
    december_drop = np.where(index.month == 12, -3.0, 0.0)
    levels = pd.DataFrame({"a": trend + december_drop}, index=index)

    changes = deseasonalized_changes(levels)

    assert np.isnan(changes["a"].iloc[0])
    assert changes["a"].iloc[1:].to_numpy() == pytest.approx(np.zeros(71), abs=1e-9)
