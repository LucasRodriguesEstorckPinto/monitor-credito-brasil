import httpx
import pandas as pd

from credit_monitor.config import DashboardSettings

_DATE_COLUMNS = ["month", "last_month", "base", "origin", "target_month"]


class ApiError(Exception):
    pass


def open_http() -> httpx.Client:
    return httpx.Client(base_url=str(DashboardSettings().api_url), timeout=15)


def fetch_table(http: httpx.Client, path: str, **filters: str | int) -> pd.DataFrame:
    try:
        response = http.get(path, params=filters)
    except httpx.TransportError as error:
        raise ApiError(f"API indisponível em {http.base_url}") from error
    if response.is_error:
        raise ApiError(_reason(response))
    table = pd.DataFrame(response.json())
    for column in table.columns.intersection(_DATE_COLUMNS):
        table[column] = pd.to_datetime(table[column])
    return table


def _reason(response: httpx.Response) -> str:
    try:
        return str(response.json()["detail"])
    except (ValueError, KeyError, TypeError):
        return f"A API respondeu com erro {response.status_code}"
