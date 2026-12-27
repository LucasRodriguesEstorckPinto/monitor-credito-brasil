import pandas as pd

from credit_monitor.analysis.study import TARGET
from credit_monitor.models.information import InformationSet, origin_date


def test_origin_is_the_twentieth_two_months_after_the_base_month() -> None:
    assert origin_date(pd.Timestamp("2019-11-01")) == pd.Timestamp("2020-01-20")


def test_each_series_ends_at_its_last_published_month(panel: pd.DataFrame) -> None:
    known = InformationSet(panel).known_at(pd.Timestamp("2019-04-20"))

    last = {column: known[column].last_valid_index() for column in known}
    assert last == {
        TARGET: pd.Timestamp("2019-02-01"),
        "household_debt": pd.Timestamp("2019-01-01"),
        "debt_service_ratio": pd.Timestamp("2019-01-01"),
        "selic_rate": pd.Timestamp("2019-03-01"),
        "ipca_12m": pd.Timestamp("2019-03-01"),
        "unemployment_rate": pd.Timestamp("2019-01-01"),
    }


def test_known_values_are_not_altered(panel: pd.DataFrame) -> None:
    known = InformationSet(panel).known_at(pd.Timestamp("2019-04-20"))

    pd.testing.assert_series_equal(known[TARGET].dropna(), panel[TARGET].loc[:"2019-02-01"])
