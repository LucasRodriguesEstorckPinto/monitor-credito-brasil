import warnings
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Self

import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

SIGNIFICANCE = 0.05


class Verdict(StrEnum):
    STATIONARY = "estacionária"
    UNIT_ROOT = "raiz unitária"
    INCONCLUSIVE = "inconclusiva"

    @classmethod
    def from_p_values(cls, adf_p: float, kpss_p: float) -> Self:
        adf_rejects_unit_root = adf_p < SIGNIFICANCE
        kpss_rejects_stationarity = kpss_p < SIGNIFICANCE
        if adf_rejects_unit_root and not kpss_rejects_stationarity:
            return cls("estacionária")
        if kpss_rejects_stationarity and not adf_rejects_unit_root:
            return cls("raiz unitária")
        return cls("inconclusiva")


@dataclass(frozen=True)
class StationarityAssessment:
    adf_p: float
    kpss_p: float

    @property
    def verdict(self) -> Verdict:
        return Verdict.from_p_values(self.adf_p, self.kpss_p)


def assess_stationarity(
    series: pd.Series, trend: Literal["c", "ct"] = "c"
) -> StationarityAssessment:
    values = series.dropna().to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        kpss_p = kpss(values, regression=trend, nlags="auto", result_object=True).pvalue
    adf_p = adfuller(values, regression=trend, autolag="AIC", result_object=True).pvalue
    return StationarityAssessment(float(adf_p), float(kpss_p))
