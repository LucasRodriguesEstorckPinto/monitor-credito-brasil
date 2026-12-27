from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from credit_monitor.domain.series import CATALOG, Observation


class MissingSeriesError(Exception):
    def __init__(self, keys: Sequence[str]) -> None:
        super().__init__(f"Sem dados de {', '.join(keys)}. Rode antes: credit-monitor collect")


def load_panel(latest: Callable[[str], Sequence[Observation]]) -> pd.DataFrame:
    observations = {series.key: latest(series.key) for series in CATALOG}
    missing = [key for key, items in observations.items() if not items]
    if missing:
        raise MissingSeriesError(missing)
    return build_panel(observations)


def build_panel(series: Mapping[str, Sequence[Observation]]) -> pd.DataFrame:
    panel = pd.DataFrame({key: _to_series(key, items) for key, items in series.items()})
    panel = panel.asfreq("MS")
    if "ipca_monthly" in panel:
        growth = 1 + panel.pop("ipca_monthly") / 100
        panel["ipca_12m"] = (growth.rolling(12).apply(lambda window: window.prod()) - 1) * 100
    return panel


def deseasonalized_changes(levels: pd.DataFrame) -> pd.DataFrame:
    changes = levels.diff()
    calendar_month = pd.DatetimeIndex(changes.index).month
    return changes - changes.groupby(calendar_month).transform("mean")


def _to_series(key: str, observations: Sequence[Observation]) -> pd.Series:
    index = pd.DatetimeIndex([item.month for item in observations])
    values = pd.Series([float(item.value) for item in observations], index=index)
    complete = pd.date_range(index.min(), index.max(), freq="MS")
    if not index.equals(complete):
        raise ValueError(f"{key}: meses ausentes")
    return values
