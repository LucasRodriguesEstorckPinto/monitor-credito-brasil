from collections.abc import Mapping
from http import HTTPStatus

import httpx
from tenacity import (
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)


class SourceError(Exception):
    pass


class _TransientSourceError(SourceError):
    pass


class JsonClient:
    def __init__(
        self, http: httpx.Client, *, attempts: int, max_backoff_seconds: float = 30
    ) -> None:
        self._http = http
        self._retrying = Retrying(
            stop=stop_after_attempt(attempts),
            wait=wait_random_exponential(max=max_backoff_seconds),
            retry=retry_if_exception_type(_TransientSourceError),
            reraise=True,
        )

    def get(self, url: str, params: Mapping[str, str] | None = None) -> object:
        return self._retrying(self._request, url, params)

    def _request(self, url: str, params: Mapping[str, str] | None) -> object:
        try:
            response = self._http.get(url, params=params)
        except httpx.TransportError as error:
            raise _TransientSourceError(f"{url}: {type(error).__name__}") from error

        status = response.status_code
        if status == HTTPStatus.TOO_MANY_REQUESTS or status >= HTTPStatus.INTERNAL_SERVER_ERROR:
            raise _TransientSourceError(f"{url}: HTTP {status}")
        if status != HTTPStatus.OK:
            raise SourceError(f"{url}: HTTP {status}: {response.text[:300]}")

        try:
            payload: object = response.json()
        except ValueError as error:
            raise _TransientSourceError(f"{url}: resposta não é JSON") from error
        return payload
