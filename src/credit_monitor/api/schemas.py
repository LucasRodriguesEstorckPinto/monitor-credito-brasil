from datetime import date
from enum import IntEnum
from typing import Literal

from pydantic import BaseModel

ScenarioKey = Literal[
    "main", "free_credit", "without_pandemic", "free_credit_without_pandemic", "through_latest"
]
Period = Literal["main", "without_pandemic", "after_accounting_change"]


class Horizon(IntEnum):
    ONE_MONTH = 1
    THREE_MONTHS = 3
    SIX_MONTHS = 6
    TWELVE_MONTHS = 12


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class SeriesSummary(BaseModel):
    key: str
    name: str
    unit: str
    source: str
    source_url: str
    last_month: date
    last_value: float


class MonthlyIndicators(BaseModel):
    month: date
    household_delinquency: float | None
    household_delinquency_free_credit: float | None
    household_debt: float | None
    debt_service_ratio: float | None
    selic_rate: float | None
    ipca_12m: float | None
    unemployment_rate: float | None


class LagCorrelation(BaseModel):
    predictor: str
    lag: int
    correlation: float
    lower: float
    upper: float
    n: int
    q_value: float
    significant: bool


class Precedence(BaseModel):
    predictor: str
    direction: Literal["predictor_to_delinquency", "delinquency_to_predictor"]
    order: int
    n: int
    cumulative_effect: float
    adjusted_p_value: float
    significant: bool


class Accuracy(BaseModel):
    horizon: int
    model: str
    n: int
    mae: float
    rmse: float
    gain_over_naive: float
    adjusted_p_value: float | None
    better_than_naive: bool


class Forecast(BaseModel):
    base: date
    origin: date
    horizon: int
    target_month: date
    model: str
    forecast: float
    actual: float | None
