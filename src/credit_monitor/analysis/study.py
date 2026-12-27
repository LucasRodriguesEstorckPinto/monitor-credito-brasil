from dataclasses import dataclass
from typing import Literal

import pandas as pd

from credit_monitor.analysis.lags import granger_table, lag_table
from credit_monitor.analysis.panel import deseasonalized_changes
from credit_monitor.analysis.stationarity import assess_stationarity

TARGET = "household_delinquency"
FREE_CREDIT_TARGET = "household_delinquency_free_credit"
PREDICTORS = (
    "household_debt",
    "debt_service_ratio",
    "selic_rate",
    "ipca_12m",
    "unemployment_rate",
)
ACCOUNTING_CHANGE = pd.Timestamp("2025-01-01")
PANDEMIC = pd.date_range("2020-03-01", "2021-12-01", freq="MS")
MAX_LAG = 24
MAX_ORDER = 12


@dataclass(frozen=True)
class Scenario:
    key: str
    target: str = TARGET
    includes_accounting_change: bool = False
    excludes_pandemic: bool = False


SCENARIOS = (
    Scenario("main"),
    Scenario("free_credit", target=FREE_CREDIT_TARGET),
    Scenario("without_pandemic", excludes_pandemic=True),
    Scenario("free_credit_without_pandemic", target=FREE_CREDIT_TARGET, excludes_pandemic=True),
    Scenario("through_latest", includes_accounting_change=True),
)


@dataclass(frozen=True)
class Study:
    stationarity: pd.DataFrame
    lags: pd.DataFrame
    precedence: pd.DataFrame


def run_study(panel: pd.DataFrame) -> Study:
    lags, precedence = [], []
    for scenario in SCENARIOS:
        levels = panel if scenario.includes_accounting_change else _before_change(panel)
        changes = deseasonalized_changes(levels)
        excluded = PANDEMIC if scenario.excludes_pandemic else None
        lags.append(
            lag_table(changes, scenario.target, PREDICTORS, MAX_LAG, excluded).assign(
                scenario=scenario.key
            )
        )
        precedence.append(
            _precedence(changes, scenario.target, excluded).assign(scenario=scenario.key)
        )
    return Study(
        stationarity=_stationarity(_before_change(panel)),
        lags=pd.concat(lags, ignore_index=True),
        precedence=pd.concat(precedence, ignore_index=True),
    )


def _before_change(panel: pd.DataFrame) -> pd.DataFrame:
    return panel[panel.index < ACCOUNTING_CHANGE]


def _precedence(
    changes: pd.DataFrame, target: str, excluded: pd.DatetimeIndex | None
) -> pd.DataFrame:
    forward = granger_table(changes, target, PREDICTORS, MAX_ORDER, excluded)
    backward = granger_table(changes, target, PREDICTORS, MAX_ORDER, excluded, reverse=True)
    return pd.concat(
        [
            forward.assign(direction="predictor_to_delinquency"),
            backward.assign(direction="delinquency_to_predictor"),
        ],
        ignore_index=True,
    )


def _stationarity(levels: pd.DataFrame) -> pd.DataFrame:
    forms: tuple[tuple[str, pd.DataFrame, Literal["c", "ct"]], ...] = (
        ("level", levels, "ct"),
        ("change", deseasonalized_changes(levels), "c"),
    )
    rows = []
    for form, frame, trend in forms:
        for key in frame.columns:
            result = assess_stationarity(frame[key], trend)
            rows.append(
                {
                    "series": key,
                    "form": form,
                    "adf_p": result.adf_p,
                    "kpss_p": result.kpss_p,
                    "verdict": str(result.verdict),
                }
            )
    return pd.DataFrame(rows)
