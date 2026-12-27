from datetime import date

import pytest

from credit_monitor.domain.series import (
    CATALOG,
    SeriesDefinition,
    SgsLocator,
    SidraLocator,
    available_from,
    is_closed,
)


@pytest.mark.parametrize(
    ("key", "locator"),
    [
        ("household_delinquency", SgsLocator(code=21084)),
        ("household_delinquency_free_credit", SgsLocator(code=21112)),
        ("household_debt", SgsLocator(code=29037)),
        ("debt_service_ratio", SgsLocator(code=29034)),
        ("selic_rate", SgsLocator(code=4189)),
        ("ipca_monthly", SidraLocator(table=1737, variable=63)),
        ("unemployment_rate", SidraLocator(table=6381, variable=4099)),
    ],
)
def test_catalog_points_to_the_official_series(
    key: str, locator: SgsLocator | SidraLocator
) -> None:
    assert {series.key: series.locator for series in CATALOG}[key] == locator


def test_catalog_keys_are_unique() -> None:
    assert len({series.key for series in CATALOG}) == len(CATALOG) == 7


def _series(lag_days: int) -> SeriesDefinition:
    return SeriesDefinition(
        key="any", name="Any", unit="%", locator=SgsLocator(code=1), publication_lag_days=lag_days
    )


@pytest.mark.parametrize(
    ("month", "expected"),
    [
        (date(2024, 2, 1), date(2024, 3, 15)),
        (date(2023, 2, 1), date(2023, 3, 15)),
        (date(2024, 12, 1), date(2025, 1, 15)),
    ],
)
def test_value_becomes_available_lag_days_after_the_month_ends(month: date, expected: date) -> None:
    assert available_from(_series(15), month) == expected


@pytest.mark.parametrize(
    ("today", "expected"),
    [(date(2026, 12, 27), False), (date(2026, 12, 31), False), (date(2027, 1, 1), True)],
)
def test_month_is_closed_only_after_its_last_day(today: date, expected: bool) -> None:
    assert is_closed(date(2026, 12, 1), today) is expected


@pytest.mark.parametrize(
    ("key", "month", "expected"),
    [
        ("household_delinquency", date(2022, 1, 1), date(2022, 3, 17)),
        ("household_delinquency", date(2022, 2, 1), date(2022, 4, 28)),
        ("household_delinquency", date(2022, 3, 1), date(2022, 7, 27)),
        ("household_delinquency", date(2022, 4, 1), date(2022, 7, 27)),
        ("household_delinquency", date(2022, 6, 1), date(2022, 8, 29)),
        ("household_debt", date(2022, 1, 1), date(2022, 4, 28)),
        ("household_debt", date(2022, 3, 1), date(2022, 7, 27)),
        ("debt_service_ratio", date(2022, 5, 1), date(2022, 8, 29)),
        ("selic_rate", date(2022, 4, 1), date(2022, 5, 1)),
    ],
)
def test_central_bank_delays_of_2022_postpone_availability(
    key: str, month: date, expected: date
) -> None:
    series = next(item for item in CATALOG if item.key == key)

    assert available_from(series, month) == expected
