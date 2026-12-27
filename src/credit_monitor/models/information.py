import pandas as pd

from credit_monitor.domain.series import CATALOG, available_from

_ORIGIN_DELAY = pd.DateOffset(months=2, days=19)
_DEFINITIONS = {series.key: series for series in CATALOG}
_DERIVED_FROM = {"ipca_12m": "ipca_monthly"}


def origin_date(base: pd.Timestamp) -> pd.Timestamp:
    return base + _ORIGIN_DELAY


def last_month(values: pd.Series) -> pd.Timestamp:
    return pd.DatetimeIndex(values.dropna().index)[-1]


class InformationSet:
    def __init__(self, panel: pd.DataFrame) -> None:
        self.panel = panel
        self.released = pd.DataFrame(
            {str(column): _release_dates(str(column), panel.index) for column in panel}, panel.index
        )

    def known_at(self, moment: pd.Timestamp) -> pd.DataFrame:
        return self.panel.where(self.released <= moment)


def _release_dates(column: str, months: pd.Index) -> list[pd.Timestamp]:
    series = _DEFINITIONS[_DERIVED_FROM.get(column, column)]
    return [pd.Timestamp(available_from(series, month.date())) for month in months]
