import csv
from collections.abc import Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert

from credit_monitor.domain.series import CATALOG, Observation
from credit_monitor.storage.repository import ObservationRepository, upsert_series
from credit_monitor.storage.tables import ObservationRow


class SnapshotRow(NamedTuple):
    series_key: str
    month: date
    recorded_at: datetime
    value: Decimal


class SnapshotReader:
    def __init__(self, path: Path) -> None:
        self._path = path

    def check(self) -> None:
        self._path.stat()

    def latest(self, series_key: str) -> list[Observation]:
        rows = [row for row in _read(self._path) if row.series_key == series_key]
        rows.sort(key=lambda row: (row.month, row.recorded_at))
        values = {row.month: row.value for row in rows}
        return [Observation(month, value) for month, value in values.items()]


def export_snapshot(engine: Engine, path: Path) -> int:
    query = select(
        ObservationRow.series_key,
        ObservationRow.month,
        ObservationRow.recorded_at,
        ObservationRow.value,
    ).order_by(ObservationRow.series_key, ObservationRow.month, ObservationRow.recorded_at)
    with engine.connect() as connection:
        rows = connection.execute(query).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(SnapshotRow._fields)
        writer.writerows(
            (row.series_key, row.month, _utc(row.recorded_at), row.value) for row in rows
        )
    return len(rows)


def load_snapshot(engine: Engine, path: Path) -> int:
    rows = [row._asdict() for row in _read(path)]
    ObservationRepository(engine).create_schema()
    with engine.begin() as connection:
        for series in CATALOG:
            upsert_series(connection, series)
        inserted = connection.execute(
            insert(ObservationRow).on_conflict_do_nothing().returning(ObservationRow.month), rows
        )
        return len(inserted.all())


def _read(path: Path) -> Iterator[SnapshotRow]:
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            yield SnapshotRow(
                row["series_key"],
                date.fromisoformat(row["month"]),
                datetime.fromisoformat(row["recorded_at"]),
                Decimal(row["value"]),
            )


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()
