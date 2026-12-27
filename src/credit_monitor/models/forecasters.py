import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from credit_monitor.analysis.study import PREDICTORS, TARGET
from credit_monitor.models.information import InformationSet, last_month, origin_date

HORIZONS = (1, 3, 6, 12)
MODELS = (
    "naive",
    "seasonal_naive",
    "sarima_history",
    "sarimax_indicators",
    "ridge_history",
    "ridge_indicators",
)
Forecast = dict[int, float]
MAX_ITERATIONS = 200

_PENALTIES = np.logspace(-1, 4, 11)
_HISTORY_FEATURES = ["target_change_1", "target_change_3", "target_change_12", "seasonal_change"]
_INDICATOR_FEATURES = [f"{name}_change_{span}" for name in PREDICTORS for span in (3, 12)]


def forecast_from(information: InformationSet, base: pd.Timestamp) -> dict[str, Forecast]:
    known = information.known_at(origin_date(base))
    with threadpool_limits(limits=1):
        history, indicators = ridge(information, base)
        return {
            "naive": naive(known, base),
            "seasonal_naive": seasonal_naive(known, base),
            "sarima_history": sarimax(known, base, with_indicators=False),
            "sarimax_indicators": sarimax(known, base, with_indicators=True),
            "ridge_history": history,
            "ridge_indicators": indicators,
        }


def naive(known: pd.DataFrame, base: pd.Timestamp) -> Forecast:
    return dict.fromkeys(HORIZONS, _last_value(known[TARGET]))


def seasonal_naive(known: pd.DataFrame, base: pd.Timestamp) -> Forecast:
    target = known[TARGET].ffill()
    return {horizon: float(target[_shift(base, horizon - 12)]) for horizon in HORIZONS}


def sarimax(known: pd.DataFrame, base: pd.Timestamp, with_indicators: bool) -> Forecast:
    last = last_month(known[TARGET])
    months = pd.date_range(known.index[0], _shift(base, max(HORIZONS)), freq="MS")
    lagged = known[list(PREDICTORS)].reindex(months).ffill().shift(1)
    start = lagged.dropna().index[0]
    future = pd.date_range(_shift(last, 1), months[-1], freq="MS")
    model = SARIMAX(
        known.loc[start:last, TARGET],
        exog=lagged.loc[start:last] if with_indicators else None,
        order=(0, 1, 1),
        seasonal_order=(0, 1, 1, 12),
    )
    fit = model.fit(disp=False, cov_type="none", maxiter=MAX_ITERATIONS)
    path = fit.forecast(len(future), exog=lagged.loc[future] if with_indicators else None)
    return {horizon: float(path[_shift(base, horizon)]) for horizon in HORIZONS}


def ridge(information: InformationSet, base: pd.Timestamp) -> tuple[Forecast, Forecast]:
    bases = pd.DatetimeIndex(information.panel.index[information.panel.index <= base])
    rows = pd.DataFrame([_features(information, month) for month in bases], bases)
    target = information.panel[TARGET]
    published = information.released[TARGET] <= origin_date(base)
    history: Forecast = {}
    indicators: Forecast = {}
    for horizon in HORIZONS:
        months = bases + pd.DateOffset(months=horizon)
        label = target.where(published).reindex(months).set_axis(bases) - rows["last_value"]
        features = rows.drop(columns="last_value").rename(
            columns={f"seasonal_change_{horizon}": "seasonal_change"}
        )
        features = features[[*_HISTORY_FEATURES, *_INDICATOR_FEATURES]]
        training = features.assign(label=label).dropna()
        last_value = float(rows["last_value"].iloc[-1])
        for forecast, columns in (
            (history, _HISTORY_FEATURES),
            (indicators, [*_HISTORY_FEATURES, *_INDICATOR_FEATURES]),
        ):
            splits = TimeSeriesSplit(n_splits=3, test_size=6, gap=horizon - 1)
            model = make_pipeline(StandardScaler(), RidgeCV(_PENALTIES, cv=splits))
            model.fit(training[columns], training["label"])
            change = model.predict(features[columns].tail(1))
            forecast[horizon] = last_value + float(change[0])
    return history, indicators


def _features(information: InformationSet, base: pd.Timestamp) -> dict[str, float]:
    known = information.known_at(origin_date(base))
    target = known[TARGET].dropna()
    if len(target) <= 12:
        return {"last_value": np.nan}
    year_before_last = target.index[-1] - pd.DateOffset(months=12)
    filled = known[TARGET].ffill()
    row = {"last_value": _last_value(target)}
    row |= {f"target_change_{span}": _change(target, span) for span in (1, 3, 12)}
    row |= {
        f"seasonal_change_{horizon}": float(
            filled.get(_shift(base, horizon - 12), np.nan) - target[year_before_last]
        )
        for horizon in HORIZONS
    }
    for predictor in PREDICTORS:
        values = known[predictor].dropna()
        row |= {f"{predictor}_change_{span}": _change(values, span) for span in (3, 12)}
    return row


def _change(values: pd.Series, span: int) -> float:
    return float(values.iloc[-1] - values.iloc[-1 - span]) if len(values) > span else np.nan


def _last_value(values: pd.Series) -> float:
    return float(values.dropna().iloc[-1])


def _shift(month: pd.Timestamp, months: int) -> pd.Timestamp:
    return month + pd.DateOffset(months=months)
