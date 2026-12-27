import csv
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert

from credit_monitor.domain.series import CATALOG
from credit_monitor.storage.repository import ObservationRepository, upsert_series
from credit_monitor.storage.tables import ObservationRow

_COLUMNS = ("series_key", "month", "recorded_at", "value")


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
        writer.writerow(_COLUMNS)
        writer.writerows(
            (row.series_key, row.month, _utc(row.recorded_at), row.value) for row in rows
        )
    return len(rows)


def load_snapshot(engine: Engine, path: Path) -> int:
    with path.open(newline="") as file:
        rows = [
            {
                "series_key": row["series_key"],
                "month": date.fromisoformat(row["month"]),
                "recorded_at": datetime.fromisoformat(row["recorded_at"]),
                "value": Decimal(row["value"]),
            }
            for row in csv.DictReader(file)
        ]
    ObservationRepository(engine).create_schema()
    with engine.begin() as connection:
        for series in CATALOG:
            upsert_series(connection, series)
        inserted = connection.execute(
            insert(ObservationRow).on_conflict_do_nothing().returning(ObservationRow.month), rows
        )
        return len(inserted.all())


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()
