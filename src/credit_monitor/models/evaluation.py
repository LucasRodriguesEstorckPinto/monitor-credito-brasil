import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from credit_monitor.analysis.study import ACCOUNTING_CHANGE, PANDEMIC

BASELINE = "naive"
FIRST_TARGET = pd.Timestamp("2019-01-01")
TWINS = {"sarimax_indicators": "sarima_history", "ridge_indicators": "ridge_history"}


def diebold_mariano(errors: np.ndarray, reference: np.ndarray) -> float:
    advantage = np.abs(errors) - np.abs(reference)
    size = len(advantage)
    if np.allclose(advantage, 0):
        return 1.0
    frequencies = np.arange(1, int(0.41 * size ** (2 / 3)) + 1)
    positions = (np.arange(1, size + 1) - 0.5) / size
    projections = np.sqrt(2 / size) * np.cos(np.pi * np.outer(frequencies, positions)) @ advantage
    statistic = advantage.mean() / np.sqrt(np.mean(projections**2) / size)
    return float(2 * stats.t.sf(abs(statistic), df=len(frequencies)))


def evaluate(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, sample in _periods(forecasts).items():
        for horizon, group in sample.groupby("horizon"):
            errors = _errors_by_model(group)
            naive_mae = errors[BASELINE].abs().mean()
            for model in map(str, errors.columns):
                mae = errors[model].abs().mean()
                rows.append(
                    {
                        "period": period,
                        "horizon": horizon,
                        "model": model,
                        "n": len(errors),
                        "mae": mae,
                        "rmse": np.sqrt((errors[model] ** 2).mean()),
                        "gain_over_naive": 1 - mae / naive_mae,
                        "p_value": _p_value(errors, model, BASELINE),
                    }
                )
    return _adjust(pd.DataFrame(rows))


def indicator_value(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for period, sample in _periods(forecasts).items():
        for horizon, group in sample.groupby("horizon"):
            errors = _errors_by_model(group)
            for model, twin in TWINS.items():
                mae, twin_mae = errors[model].abs().mean(), errors[twin].abs().mean()
                rows.append(
                    {
                        "period": period,
                        "horizon": horizon,
                        "model": model,
                        "compared_with": twin,
                        "n": len(errors),
                        "gain": 1 - mae / twin_mae,
                        "p_value": _p_value(errors, model, twin),
                    }
                )
    return _adjust(pd.DataFrame(rows))


def _periods(forecasts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    scored = forecasts.dropna(subset=["actual"])
    scored = scored[scored["target_month"] >= FIRST_TARGET]
    main = scored[scored["target_month"] < ACCOUNTING_CHANGE]
    return {
        "main": main,
        "without_pandemic": main[~main["target_month"].isin(PANDEMIC)],
        "after_accounting_change": scored[scored["target_month"] >= ACCOUNTING_CHANGE],
    }


def _errors_by_model(group: pd.DataFrame) -> pd.DataFrame:
    errors = group.assign(error=group["forecast"] - group["actual"])
    return errors.pivot(index="target_month", columns="model", values="error").dropna()


def _p_value(errors: pd.DataFrame, model: str, reference: str) -> float:
    if model == reference:
        return np.nan
    return diebold_mariano(errors[model].to_numpy(), errors[reference].to_numpy())


def _adjust(table: pd.DataFrame) -> pd.DataFrame:
    table["adjusted_p_value"] = np.nan
    for _, group in table.dropna(subset=["p_value"]).groupby("period"):
        adjusted = multipletests(group["p_value"], method="holm")[1]
        table.loc[group.index, "adjusted_p_value"] = adjusted
    return table
