from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from threading import Barrier
from time import sleep

import pytest
from sqlalchemy import Engine, event, func, select

from credit_monitor.domain.series import CATALOG, Observation
from credit_monitor.storage.repository import ObservationRepository, SaveResult
from credit_monitor.storage.tables import ObservationRow

SERIES = CATALOG[0]
JANUARY = Observation(date(2024, 1, 1), Decimal("3.75"))
FEBRUARY = Observation(date(2024, 2, 1), Decimal("3.80"))
FIRST_RUN = datetime(2024, 3, 1, tzinfo=UTC)
SECOND_RUN = datetime(2024, 4, 1, tzinfo=UTC)


@pytest.fixture
def repository(engine: Engine) -> ObservationRepository:
    repository = ObservationRepository(engine)
    repository.create_schema()
    return repository


def _row_count(engine: Engine) -> int:
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(ObservationRow)).scalar_one()


def test_returns_saved_observations_in_chronological_order(
    repository: ObservationRepository,
) -> None:
    result = repository.save(SERIES, [FEBRUARY, JANUARY], FIRST_RUN)

    assert result == SaveResult(inserted=2, revised=0, unchanged=0)
    assert repository.latest(SERIES.key) == [JANUARY, FEBRUARY]


def test_saving_the_same_data_twice_writes_nothing(
    repository: ObservationRepository, engine: Engine
) -> None:
    repository.save(SERIES, [JANUARY, FEBRUARY], FIRST_RUN)

    result = repository.save(SERIES, [JANUARY, FEBRUARY], SECOND_RUN)

    assert result == SaveResult(inserted=0, revised=0, unchanged=2)
    assert _row_count(engine) == 2


def test_revision_keeps_the_original_value_and_becomes_the_latest(
    repository: ObservationRepository, engine: Engine
) -> None:
    repository.save(SERIES, [JANUARY], FIRST_RUN)
    revised = replace(JANUARY, value=Decimal("3.79"))

    result = repository.save(SERIES, [revised], SECOND_RUN)

    assert result == SaveResult(inserted=0, revised=1, unchanged=0)
    assert repository.latest(SERIES.key) == [revised]
    assert _row_count(engine) == 2


def test_preserves_every_decimal_place_so_reruns_are_not_mistaken_for_revisions(
    repository: ObservationRepository,
) -> None:
    precise = Observation(date(2024, 1, 1), Decimal("0.123456789"))
    repository.save(SERIES, [precise], FIRST_RUN)

    assert repository.save(SERIES, [precise], SECOND_RUN).unchanged == 1


def test_series_do_not_mix(repository: ObservationRepository) -> None:
    repository.save(SERIES, [JANUARY], FIRST_RUN)
    repository.save(CATALOG[1], [FEBRUARY], FIRST_RUN)

    assert repository.latest(SERIES.key) == [JANUARY]


def test_concurrent_runs_do_not_duplicate_observations(
    repository: ObservationRepository, engine: Engine
) -> None:
    repository.save(SERIES, [JANUARY], FIRST_RUN)
    workers = 3
    start = Barrier(workers)
    event.listen(engine, "commit", lambda _: sleep(0.1))

    def run(day: int) -> SaveResult:
        start.wait()
        return repository.save(SERIES, [FEBRUARY], datetime(2024, 4, day, tzinfo=UTC))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run, range(1, workers + 1)))

    assert sum(result.inserted for result in results) == 1
    assert _row_count(engine) == 2


def test_creating_the_schema_twice_is_harmless(repository: ObservationRepository) -> None:
    repository.save(SERIES, [JANUARY], FIRST_RUN)

    repository.create_schema()

    assert repository.latest(SERIES.key) == [JANUARY]
