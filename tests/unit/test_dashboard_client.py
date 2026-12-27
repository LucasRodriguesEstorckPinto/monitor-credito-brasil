import httpx
import pandas as pd
import pytest

from credit_monitor.dashboard.client import ApiError, fetch_table


def _http(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url="http://api", transport=handler)


def test_returns_a_table_with_dates_parsed() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.params["horizon"] == "3"
        return httpx.Response(200, json=[{"target_month": "2026-10-01", "actual": None}])

    table = fetch_table(_http(httpx.MockTransport(respond)), "/forecasts", horizon=3)

    assert table["target_month"].item() == pd.Timestamp("2026-10-01")
    assert table["actual"].isna().all()


def test_api_message_reaches_the_user() -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(503, json={"detail": "Rode antes: credit-monitor collect"})
    )

    with pytest.raises(ApiError, match="credit-monitor collect"):
        fetch_table(_http(transport), "/panel")


def test_unexpected_error_without_json_is_still_readable() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500, text="Internal Server Error"))

    with pytest.raises(ApiError, match="500"):
        fetch_table(_http(transport), "/panel")


def test_unreachable_api_is_explained() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError, match="API indisponível"):
        fetch_table(_http(httpx.MockTransport(refuse)), "/panel")
