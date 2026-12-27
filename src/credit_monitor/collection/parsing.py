from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from credit_monitor.collection.http import SourceError
from credit_monitor.domain.series import Observation


def parse_value(raw: object) -> Decimal:
    try:
        value = Decimal(str(raw))
    except InvalidOperation as error:
        raise ValueError(f"valor inválido: {raw!r}") from error
    if not value.is_finite():
        raise ValueError(f"valor inválido: {raw!r}")
    return value


def in_chronological_order(observations: Iterable[Observation], origin: str) -> list[Observation]:
    ordered = sorted(observations)
    if not ordered:
        raise SourceError(f"{origin}: nenhuma observação")
    if len({observation.month for observation in ordered}) != len(ordered):
        raise SourceError(f"{origin}: meses duplicados")
    return ordered
