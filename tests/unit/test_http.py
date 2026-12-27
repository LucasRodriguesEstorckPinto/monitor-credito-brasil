from collections.abc import Callable

import httpx
import pytest

from credit_monitor.collection.http import JsonClient, SourceError

URL = "https://example.test/data"


def _client(handler: Callable[[httpx.Request], httpx.Response], attempts: int = 3) -> JsonClient:
    return JsonClient(
        httpx.Client(transport=httpx.MockTransport(handler)),
        attempts=attempts,
        max_backoff_seconds=0,
    )


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_transient_status_and_returns_the_payload(status: int) -> None:
    responses = iter([httpx.Response(status), httpx.Response(200, json=[1])])

    assert _client(lambda _: next(responses)).get(URL) == [1]


def test_retries_timeouts() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json=[1])

    assert _client(handler).get(URL) == [1]


def test_gives_up_after_the_configured_attempts() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    with pytest.raises(SourceError, match="503"):
        _client(handler, attempts=3).get(URL)
    assert calls == 3


def test_does_not_retry_client_errors_and_reports_the_source_message() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="excedeu o limite: 100000")

    with pytest.raises(SourceError, match="excedeu o limite"):
        _client(handler).get(URL)
    assert calls == 1


def test_retries_html_served_with_status_200() -> None:
    responses = iter([httpx.Response(200, text="<html>"), httpx.Response(200, json=[1])])

    assert _client(lambda _: next(responses)).get(URL) == [1]
