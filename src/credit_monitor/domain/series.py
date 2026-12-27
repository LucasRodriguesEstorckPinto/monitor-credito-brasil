from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal


@dataclass(frozen=True)
class SgsLocator:
    code: int


@dataclass(frozen=True)
class SidraLocator:
    table: int
    variable: int


@dataclass(frozen=True)
class SeriesDefinition:
    key: str
    name: str
    unit: str
    locator: SgsLocator | SidraLocator
    publication_lag_days: int
    credit_note_delay_months: int | None = None


@dataclass(frozen=True, order=True)
class Observation:
    month: date
    value: Decimal


CATALOG = (
    SeriesDefinition(
        key="household_delinquency",
        name="Inadimplência da carteira de crédito - Pessoas físicas - Total",
        unit="% da carteira",
        locator=SgsLocator(code=21084),
        publication_lag_days=45,
        credit_note_delay_months=0,
    ),
    SeriesDefinition(
        key="household_delinquency_free_credit",
        name="Inadimplência da carteira de crédito com recursos livres - Pessoas físicas - Total",
        unit="% da carteira",
        locator=SgsLocator(code=21112),
        publication_lag_days=45,
        credit_note_delay_months=0,
    ),
    SeriesDefinition(
        key="household_debt",
        name="Endividamento das famílias com o SFN em relação à renda dos últimos doze meses",
        unit="% da renda",
        locator=SgsLocator(code=29037),
        publication_lag_days=75,
        credit_note_delay_months=1,
    ),
    SeriesDefinition(
        key="debt_service_ratio",
        name="Comprometimento de renda das famílias com o serviço da dívida com o SFN",
        unit="% da renda",
        locator=SgsLocator(code=29034),
        publication_lag_days=75,
        credit_note_delay_months=1,
    ),
    SeriesDefinition(
        key="selic_rate",
        name="Selic acumulada no mês anualizada base 252",
        unit="% a.a.",
        locator=SgsLocator(code=4189),
        publication_lag_days=1,
    ),
    SeriesDefinition(
        key="ipca_monthly",
        name="IPCA - Variação mensal",
        unit="% a.m.",
        locator=SidraLocator(table=1737, variable=63),
        publication_lag_days=15,
    ),
    SeriesDefinition(
        key="unemployment_rate",
        name="Taxa de desocupação - trimestre móvel",
        unit="% da força de trabalho",
        locator=SidraLocator(table=6381, variable=4099),
        publication_lag_days=62,
    ),
)


_LATE_CREDIT_NOTES = {
    date(2022, 2, 1): date(2022, 4, 28),
    date(2022, 3, 1): date(2022, 7, 27),
    date(2022, 4, 1): date(2022, 7, 27),
    date(2022, 5, 1): date(2022, 8, 29),
    date(2022, 6, 1): date(2022, 8, 29),
    date(2022, 7, 1): date(2022, 9, 28),
}


def available_from(series: SeriesDefinition, month: date) -> date:
    regular = _last_day(month) + timedelta(days=series.publication_lag_days)
    if series.credit_note_delay_months is None:
        return regular
    note_month = month
    for _ in range(series.credit_note_delay_months):
        note_month = _last_day(note_month) + timedelta(days=1)
    return max(regular, _LATE_CREDIT_NOTES.get(note_month, regular))


def is_closed(month: date, today: date) -> bool:
    return _last_day(month) < today


def _last_day(month: date) -> date:
    return (month.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
