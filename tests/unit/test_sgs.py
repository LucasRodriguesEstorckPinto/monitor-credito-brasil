from datetime import date
from decimal import Decimal

import httpx
import pytest

from credit_monitor.collection.http import JsonClient, SourceError
from credit_monitor.collection.sgs import fetch_sgs
from credit_monitor.domain.series import Observation, SgsLocator


def _client(payload: object, requests: list[httpx.Request] | None = None) -> JsonClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        return httpx.Response(200, json=payload)

    return JsonClient(httpx.Client(transport=httpx.MockTransport(handler)), attempts=1)


def test_requests_the_series_from_the_start_date() -> None:
    requests: list[httpx.Request] = []

    fetch_sgs(
        _client([{"data": "01/03/2011", "valor": "4.62"}], requests),
        SgsLocator(code=21084),
        date(2005, 1, 1),
    )

    url = requests[0].url
    assert url.path == "/dados/serie/bcdata.sgs.21084/dados"
    assert dict(url.params) == {"formato": "json", "dataInicial": "01/01/2005"}


def test_returns_observations_in_chronological_order() -> None:
    payload = [{"data": "01/09/2026", "valor": "29.02"}, {"data": "01/08/2026", "valor": "28.93"}]

    assert fetch_sgs(_client(payload), SgsLocator(code=29034), date(2005, 1, 1)) == [
        Observation(date(2026, 8, 1), Decimal("28.93")),
        Observation(date(2026, 9, 1), Decimal("29.02")),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"error": "x"},
        [{"data": "2026-08-01", "valor": "1"}],
        [{"data": "01/08/2026", "valor": ""}],
        [{"data": "01/08/2026", "valor": "NaN"}],
        [{"data": "01/08/2026", "valor": None}],
        [{"data": "01/08/2026"}],
        [{"data": "15/08/2026", "valor": "1"}],
        [{"data": "01/08/2026", "valor": "1"}, {"data": "01/08/2026", "valor": "2"}],
    ],
)
def test_rejects_payloads_it_cannot_trust(payload: object) -> None:
    with pytest.raises(SourceError):
        fetch_sgs(_client(payload), SgsLocator(code=1), date(2005, 1, 1))
