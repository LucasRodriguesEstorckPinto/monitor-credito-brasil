from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Connection, Engine, insert, select, text
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.dialects.postgresql import insert as upsert

from credit_monitor.domain.series import Observation, SeriesDefinition
from credit_monitor.storage.tables import Base, ObservationRow, SeriesRow


@dataclass(frozen=True)
class SaveResult:
    inserted: int
    revised: int
    unchanged: int


class ObservationRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_schema(self) -> None:
        Base.metadata.create_all(self._engine)

    def check(self) -> None:
        with self._engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    def save(
        self, series: SeriesDefinition, observations: Sequence[Observation], recorded_at: datetime
    ) -> SaveResult:
        with self._engine.begin() as connection:
            upsert_series(connection, series)
            known = {item.month: item.value for item in _latest(connection, series.key)}
            new = [item for item in observations if item.month not in known]
            revised = [
                item
                for item in observations
                if item.month in known and item.value != known[item.month]
            ]
            changed = [*new, *revised]
            if changed:
                connection.execute(
                    insert(ObservationRow),
                    [
                        {
                            "series_key": series.key,
                            "month": item.month,
                            "recorded_at": recorded_at,
                            "value": item.value,
                        }
                        for item in changed
                    ],
                )
        return SaveResult(len(new), len(revised), len(observations) - len(changed))

    def latest(self, series_key: str) -> list[Observation]:
        with self._engine.connect() as connection:
            return _latest(connection, series_key)


def upsert_series(connection: Connection, series: SeriesDefinition) -> None:
    attributes = {"name": series.name, "unit": series.unit}
    connection.execute(
        upsert(SeriesRow)
        .values(key=series.key, **attributes)
        .on_conflict_do_update(index_elements=[SeriesRow.key], set_=attributes)
    )


def _latest(connection: Connection, series_key: str) -> list[Observation]:
    rows = connection.execute(
        select(ObservationRow.month, ObservationRow.value)
        .where(ObservationRow.series_key == series_key)
        .ext(distinct_on(ObservationRow.month))
        .order_by(ObservationRow.month, ObservationRow.recorded_at.desc())
    )
    return [Observation(row.month, row.value) for row in rows]
