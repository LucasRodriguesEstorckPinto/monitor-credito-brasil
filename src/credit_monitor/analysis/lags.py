from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests
from statsmodels.tools import add_constant
from statsmodels.tsa.ar_model import AutoReg, ar_select_order

_MAX_WHITENING_ORDER = 12


def prewhitened_cross_correlation(
    target: pd.Series,
    predictor: pd.Series,
    max_lag: int,
    excluded: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    coefficients = _whitening_filter(predictor.dropna())
    white_predictor = _apply_filter(predictor, coefficients)
    filtered_target = _apply_filter(target, coefficients)
    if excluded is not None:
        filtered_target = filtered_target.drop(excluded, errors="ignore")

    rows = []
    for lag in range(max_lag + 1):
        pairs = pd.DataFrame(
            {"target": filtered_target, "predictor": white_predictor.shift(lag)}
        ).dropna()
        correlation = float(np.corrcoef(pairs.to_numpy().T)[0, 1])
        standard_error = 1 / np.sqrt(len(pairs) - 3)
        center = np.arctanh(correlation)
        margin = stats.norm.ppf(0.975) * standard_error
        rows.append(
            {
                "lag": lag,
                "correlation": correlation,
                "lower": np.tanh(center - margin),
                "upper": np.tanh(center + margin),
                "p_value": 2 * stats.norm.sf(abs(center) / standard_error),
                "n": len(pairs),
            }
        )
    return pd.DataFrame(rows)


def lag_table(
    changes: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
    max_lag: int,
    excluded: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    tables = []
    for predictor in predictors:
        table = prewhitened_cross_correlation(
            changes[target], changes[predictor], max_lag, excluded
        )
        table.insert(0, "predictor", predictor)
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    combined["q_value"] = multipletests(combined["p_value"], method="fdr_bh")[1]
    return combined


@dataclass(frozen=True)
class GrangerResult:
    order: int
    n: int
    cumulative_effect: float
    p_value: float


def granger_test(
    changes: pd.DataFrame,
    effect: str,
    cause: str,
    max_order: int,
    excluded: pd.DatetimeIndex | None = None,
) -> GrangerResult:
    sample = _lagged(changes, [effect, cause], max_order)
    sample[effect] = changes[effect]
    sample = sample.dropna()
    if excluded is not None:
        sample = sample.drop(excluded, errors="ignore")
    order = _own_history_order(sample, effect, max_order)
    regressors = add_constant(sample[_lag_names([effect, cause], order)])
    fit = OLS(sample[effect], regressors).fit(cov_type="HC3", use_t=True)
    terms = _lag_names([cause], order)
    restriction = np.array([[name == term for name in fit.params.index] for term in terms])
    return GrangerResult(
        order=order,
        n=int(fit.nobs),
        cumulative_effect=float(fit.params[terms].sum()),
        p_value=float(fit.f_test(restriction.astype(float)).pvalue),
    )


def granger_table(
    changes: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
    max_order: int,
    excluded: pd.DatetimeIndex | None = None,
    reverse: bool = False,
) -> pd.DataFrame:
    rows = []
    for predictor in predictors:
        effect, cause = (predictor, target) if reverse else (target, predictor)
        result = granger_test(changes, effect, cause, max_order, excluded)
        rows.append({"predictor": predictor, **asdict(result)})
    table = pd.DataFrame(rows)
    table["adjusted_p_value"] = multipletests(table["p_value"], method="holm")[1]
    return table


def _lagged(changes: pd.DataFrame, columns: Sequence[str], max_order: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            f"{column}_{lag}": changes[column].shift(lag)
            for column in columns
            for lag in range(1, max_order + 1)
        }
    )


def _own_history_order(sample: pd.DataFrame, effect: str, max_order: int) -> int:
    current = sample[effect].to_numpy()
    history = sample[_lag_names([effect], max_order)].to_numpy()
    return min(
        range(1, max_order + 1),
        key=lambda order: float(OLS(current, add_constant(history[:, :order])).fit().aic),
    )


def _lag_names(columns: Sequence[str], order: int) -> list[str]:
    return [f"{column}_{lag}" for column in columns for lag in range(1, order + 1)]


def _whitening_filter(series: pd.Series) -> np.ndarray:
    selected = ar_select_order(series, maxlag=_MAX_WHITENING_ORDER, ic="aic").ar_lags
    if not selected:
        return np.array([])
    return np.asarray(AutoReg(series, lags=selected).fit().params)[1:]


def _apply_filter(series: pd.Series, coefficients: np.ndarray) -> pd.Series:
    filtered = series.copy()
    for order, coefficient in enumerate(coefficients, start=1):
        filtered = filtered - coefficient * series.shift(order)
    return filtered
