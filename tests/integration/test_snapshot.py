from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import Engine

from credit_monitor.domain.series import CATALOG, Observation
from credit_monitor.storage.repository import ObservationRepository
from credit_monitor.storage.snapshot import SnapshotReader, export_snapshot, load_snapshot

SERIES = CATALOG[0]
MONTH = date(2026, 10, 1)
FIRST = datetime(2026, 12, 1, tzinfo=UTC)
LATER = datetime(2027, 6, 21, 12, 30, tzinfo=UTC)
VERSIONED = Path(__file__).parents[2] / "data/snapshot/observations.csv"


@pytest.fixture
def repository(engine: Engine) -> ObservationRepository:
    repository = ObservationRepository(engine)
    repository.create_schema()
    return repository


def test_revisions_survive_a_round_trip(
    engine: Engine, repository: ObservationRepository, tmp_path: Path
) -> None:
    repository.save(SERIES, [Observation(MONTH, Decimal("6.10"))], FIRST)
    repository.save(SERIES, [Observation(MONTH, Decimal("6.13"))], LATER)
    path = tmp_path / "new" / "observations.csv"
    export_snapshot(engine, path)
    exported = path.read_text()
    assert exported.splitlines() == [
        "series_key,month,recorded_at,value",
        "household_delinquency,2026-10-01,2026-12-01T00:00:00+00:00,6.10",
        "household_delinquency,2026-10-01,2027-06-21T12:30:00+00:00,6.13",
    ]

    with engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE observation, series")

    assert load_snapshot(engine, path) == 2
    export_snapshot(engine, path)
    assert path.read_text() == exported


def test_loading_twice_adds_nothing(engine: Engine) -> None:
    assert load_snapshot(engine, VERSIONED) > 0
    assert load_snapshot(engine, VERSIONED) == 0


def test_loading_never_hides_a_more_recent_collection(
    engine: Engine, repository: ObservationRepository, tmp_path: Path
) -> None:
    path = tmp_path / "observations.csv"
    repository.save(SERIES, [Observation(MONTH, Decimal("6.10"))], FIRST)
    export_snapshot(engine, path)
    repository.save(SERIES, [Observation(MONTH, Decimal("6.13"))], LATER)

    load_snapshot(engine, path)

    assert repository.latest(SERIES.key) == [Observation(MONTH, Decimal("6.13"))]


def test_versioned_snapshot_covers_every_series(engine: Engine) -> None:
    load_snapshot(engine, VERSIONED)

    repository = ObservationRepository(engine)
    assert all(repository.latest(series.key) for series in CATALOG)


def test_reading_the_file_matches_reading_the_database(engine: Engine) -> None:
    load_snapshot(engine, VERSIONED)
    repository = ObservationRepository(engine)
    reader = SnapshotReader(VERSIONED)

    for series in CATALOG:
        assert reader.latest(series.key) == repository.latest(series.key)


def test_reading_the_file_uses_the_most_recent_revision(tmp_path: Path) -> None:
    path = tmp_path / "observations.csv"
    path.write_text(
        "series_key,month,recorded_at,value\n"
        "household_delinquency,2026-10-01,2027-06-21T12:30:00+00:00,6.13\n"
        "household_delinquency,2026-10-01,2026-12-01T00:00:00+00:00,6.10\n"
    )

    assert SnapshotReader(path).latest(SERIES.key) == [Observation(MONTH, Decimal("6.13"))]
