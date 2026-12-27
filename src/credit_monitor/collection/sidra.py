from datetime import date

from credit_monitor.collection.http import JsonClient, SourceError
from credit_monitor.collection.parsing import in_chronological_order, parse_value
from credit_monitor.domain.series import Observation, SidraLocator

_URL = "https://apisidra.ibge.gov.br/values/t/{table}/n1/all/v/{variable}/p/{start:%Y%m}-209912/h/n"
_UNAVAILABLE = "..."


def fetch_sidra(client: JsonClient, locator: SidraLocator, start: date) -> list[Observation]:
    origin = f"SIDRA {locator.table}/{locator.variable}"
    payload = client.get(_URL.format(table=locator.table, variable=locator.variable, start=start))
    if not isinstance(payload, list):
        raise SourceError(f"{origin}: formato inesperado")
    try:
        observations = [_parse(row) for row in payload if row["V"] != _UNAVAILABLE]
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"{origin}: {error!r}") from error
    return in_chronological_order(observations, origin)


def _parse(row: dict[str, str]) -> Observation:
    period = row["D3C"]
    return Observation(date(int(period[:4]), int(period[4:]), 1), parse_value(row["V"]))
