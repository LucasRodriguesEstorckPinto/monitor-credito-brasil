from datetime import date
from decimal import Decimal

import httpx
import pytest

from credit_monitor.collection.http import JsonClient, SourceError
from credit_monitor.collection.sidra import fetch_sidra
from credit_monitor.domain.series import Observation, SidraLocator

LOCATOR = SidraLocator(table=1737, variable=63)


def _client(payload: object, requests: list[httpx.Request] | None = None) -> JsonClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(200, json=payload)

    return JsonClient(httpx.Client(transport=httpx.MockTransport(handler)), attempts=1)


def _row(period: str, value: str) -> dict[str, str]:
    return {"D1C": "1", "D2C": "63", "D3C": period, "V": value}


def test_requests_brazil_from_the_start_month_onwards() -> None:
    requests: list[httpx.Request] = []

    fetch_sidra(_client([_row("200501", "0.58")], requests), LOCATOR, date(2005, 1, 1))

    assert requests[0].url.path == "/values/t/1737/n1/all/v/63/p/200501-209912/h/n"


def test_returns_observations_in_chronological_order() -> None:
    payload = [_row("202611", "0.36"), _row("202610", "0.14")]

    assert fetch_sidra(_client(payload), LOCATOR, date(2005, 1, 1)) == [
        Observation(date(2026, 10, 1), Decimal("0.14")),
        Observation(date(2026, 11, 1), Decimal("0.36")),
    ]


def test_skips_values_the_source_marks_as_unavailable() -> None:
    payload = [_row("197912", "..."), _row("198001", "6.62")]

    assert fetch_sidra(_client(payload), LOCATOR, date(1979, 12, 1)) == [
        Observation(date(1980, 1, 1), Decimal("6.62"))
    ]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [_row("202611", "...")],
        [_row("202613", "1")],
        [_row("202611", "X")],
        [{"V": "1"}],
        [_row("202611", "1"), _row("202611", "2")],
    ],
)
def test_rejects_payloads_it_cannot_trust(payload: object) -> None:
    with pytest.raises(SourceError):
        fetch_sidra(_client(payload), LOCATOR, date(2005, 1, 1))
