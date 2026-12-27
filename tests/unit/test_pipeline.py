from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from credit_monitor.collection.http import SourceError
from credit_monitor.domain.series import CATALOG, Observation, SeriesDefinition
from credit_monitor.pipeline import SeriesOutcome, collect
from credit_monitor.storage.repository import SaveResult

NOVEMBER = Observation(date(2026, 11, 1), Decimal("13.65"))
DECEMBER = Observation(date(2026, 12, 1), Decimal("13.65"))


class RecordingStore:
    def __init__(self) -> None:
        self.saved: dict[str, list[Observation]] = {}

    def save(
        self, series: SeriesDefinition, observations: Sequence[Observation], recorded_at: datetime
    ) -> SaveResult:
        self.saved[series.key] = list(observations)
        return SaveResult(inserted=len(observations), revised=0, unchanged=0)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 12, 27, 12, tzinfo=UTC), [NOVEMBER]),
        (datetime(2027, 1, 1, 2, tzinfo=UTC), [NOVEMBER]),
        (datetime(2027, 1, 1, 3, tzinfo=UTC), [NOVEMBER, DECEMBER]),
    ],
)
def test_ignores_the_month_still_in_progress_in_brazil(
    now: datetime, expected: list[Observation]
) -> None:
    store = RecordingStore()

    collect(CATALOG[:1], lambda _: [NOVEMBER, DECEMBER], store.save, now)

    assert store.saved[CATALOG[0].key] == expected


def test_a_failing_source_is_reported_without_stopping_the_others() -> None:
    store = RecordingStore()

    def fetch(series: SeriesDefinition) -> list[Observation]:
        if series == CATALOG[0]:
            raise SourceError("SGS fora do ar")
        return [NOVEMBER]

    outcomes = collect(CATALOG[:2], fetch, store.save, datetime(2026, 12, 27, tzinfo=UTC))

    assert outcomes == [
        SeriesOutcome(CATALOG[0], None, "SGS fora do ar"),
        SeriesOutcome(CATALOG[1], SaveResult(inserted=1, revised=0, unchanged=0), None),
    ]
    assert list(store.saved) == [CATALOG[1].key]
