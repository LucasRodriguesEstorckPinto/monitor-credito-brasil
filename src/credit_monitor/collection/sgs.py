from datetime import date, datetime

from credit_monitor.collection.http import JsonClient, SourceError
from credit_monitor.collection.parsing import in_chronological_order, parse_value
from credit_monitor.domain.series import Observation, SgsLocator

_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
_DATE_FORMAT = "%d/%m/%Y"


def fetch_sgs(client: JsonClient, locator: SgsLocator, start: date) -> list[Observation]:
    origin = f"SGS {locator.code}"
    payload = client.get(
        _URL.format(code=locator.code),
        {"formato": "json", "dataInicial": start.strftime(_DATE_FORMAT)},
    )
    if not isinstance(payload, list):
        raise SourceError(f"{origin}: formato inesperado")
    try:
        observations = [_parse(row) for row in payload]
    except (KeyError, TypeError, ValueError) as error:
        raise SourceError(f"{origin}: {error!r}") from error
    return in_chronological_order(observations, origin)


def _parse(row: dict[str, str]) -> Observation:
    month = datetime.strptime(row["data"], _DATE_FORMAT).date()  # noqa: DTZ007
    if month.day != 1:
        raise ValueError(f"data não mensal: {row['data']}")
    return Observation(month, parse_value(row["valor"]))
