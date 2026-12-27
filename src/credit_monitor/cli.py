import argparse
import sys
from datetime import UTC, datetime

import httpx
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import OperationalError

from credit_monitor.collection.http import JsonClient
from credit_monitor.collection.sgs import fetch_sgs
from credit_monitor.collection.sidra import fetch_sidra
from credit_monitor.config import Settings
from credit_monitor.domain.series import (
    CATALOG,
    Observation,
    SeriesDefinition,
    SgsLocator,
    SidraLocator,
)
from credit_monitor.pipeline import SeriesOutcome, collect
from credit_monitor.storage.repository import ObservationRepository


def main() -> int:
    parser = argparse.ArgumentParser(prog="credit-monitor")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("collect", help="coleta as séries do Banco Central e do IBGE")
    parser.parse_args()

    settings = Settings()
    engine = create_engine(settings.database_url.get_secret_value())
    try:
        with httpx.Client(timeout=settings.http_timeout_seconds) as http:
            return run_collection(settings, engine, http)
    except OperationalError as error:
        reason = str(error.orig).splitlines()[0]
        print(f"Banco de dados indisponível: {reason}", file=sys.stderr)
        return 1


def run_collection(settings: Settings, engine: Engine, http: httpx.Client) -> int:
    client = JsonClient(http, attempts=settings.http_attempts)
    repository = ObservationRepository(engine)
    repository.create_schema()

    def fetch(series: SeriesDefinition) -> list[Observation]:
        match series.locator:
            case SgsLocator():
                return fetch_sgs(client, series.locator, settings.collection_start)
            case SidraLocator():
                return fetch_sidra(client, series.locator, settings.collection_start)

    outcomes = collect(CATALOG, fetch, repository.save, datetime.now(UTC))
    for outcome in outcomes:
        _report(outcome)
    return int(any(outcome.error for outcome in outcomes))


def _report(outcome: SeriesOutcome) -> None:
    key = outcome.series.key
    if outcome.result is None:
        print(f"{key}: FALHA: {outcome.error}", file=sys.stderr)
        return
    result = outcome.result
    print(
        f"{key}: {result.inserted} novas, {result.revised} revisadas, "
        f"{result.unchanged} inalteradas"
    )
