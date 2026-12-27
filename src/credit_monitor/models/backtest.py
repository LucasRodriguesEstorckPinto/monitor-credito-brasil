import pandas as pd
from joblib import Parallel, delayed

from credit_monitor.analysis.study import TARGET
from credit_monitor.models.forecasters import HORIZONS, forecast_from
from credit_monitor.models.information import InformationSet, last_month, origin_date


def run_backtest(panel: pd.DataFrame, first_target: pd.Timestamp) -> pd.DataFrame:
    information = InformationSet(panel)
    first_base = first_target - pd.DateOffset(months=max(HORIZONS))
    bases = pd.date_range(first_base, last_month(panel[TARGET]), freq="MS")
    batches = Parallel(n_jobs=-1)(delayed(_forecasts)(information, base) for base in bases)
    return pd.DataFrame([row for batch in batches for row in batch])


def _forecasts(information: InformationSet, base: pd.Timestamp) -> list[dict[str, object]]:
    actual = information.panel[TARGET]
    rows: list[dict[str, object]] = []
    for model, path in forecast_from(information, base).items():
        for horizon, forecast in path.items():
            target_month = base + pd.DateOffset(months=horizon)
            rows.append(
                {
                    "base": base,
                    "origin": origin_date(base),
                    "horizon": horizon,
                    "target_month": target_month,
                    "model": model,
                    "forecast": forecast,
                    "actual": float(actual.get(target_month, float("nan"))),
                }
            )
    return rows
