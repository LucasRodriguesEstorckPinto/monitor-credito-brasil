from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from credit_monitor.collection.http import SourceError
from credit_monitor.domain.series import Observation, SeriesDefinition, is_closed
from credit_monitor.storage.repository import SaveResult

_BRAZIL = ZoneInfo("America/Sao_Paulo")


@dataclass(frozen=True)
class SeriesOutcome:
    series: SeriesDefinition
    result: SaveResult | None
    error: str | None


def collect(
    catalog: Iterable[SeriesDefinition],
    fetch: Callable[[SeriesDefinition], Sequence[Observation]],
    save: Callable[[SeriesDefinition, Sequence[Observation], datetime], SaveResult],
    now: datetime,
) -> list[SeriesOutcome]:
    today = now.astimezone(_BRAZIL).date()
    outcomes = []
    for series in catalog:
        try:
            observations = fetch(series)
        except SourceError as error:
            outcomes.append(SeriesOutcome(series, None, str(error)))
            continue
        closed = [item for item in observations if is_closed(item.month, today)]
        outcomes.append(SeriesOutcome(series, save(series, closed, now), None))
    return outcomes
