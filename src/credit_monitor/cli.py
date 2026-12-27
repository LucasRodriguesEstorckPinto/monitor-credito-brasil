import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import OperationalError

from credit_monitor.analysis.charts import save_figures
from credit_monitor.analysis.panel import build_panel
from credit_monitor.analysis.study import run_study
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
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="coleta as séries do Banco Central e do IBGE")
    analyze = commands.add_parser("analyze", help="gera as tabelas e os gráficos de defasagem")
    analyze.add_argument("--output", type=Path, default=Path("reports"))
    arguments = parser.parse_args()

    settings = Settings()
    engine = create_engine(settings.database_url.get_secret_value())
    try:
        if arguments.command == "analyze":
            return run_analysis(engine, arguments.output)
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


def run_analysis(engine: Engine, output: Path) -> int:
    repository = ObservationRepository(engine)
    repository.create_schema()
    observations = {series.key: repository.latest(series.key) for series in CATALOG}
    missing = [key for key, items in observations.items() if not items]
    if missing:
        print(
            f"Sem dados de {', '.join(missing)}. Rode antes: credit-monitor collect",
            file=sys.stderr,
        )
        return 1

    panel = build_panel(observations)
    study = run_study(panel)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name in ("stationarity", "lags", "precedence"):
        table = getattr(study, name)
        table.to_csv(tables / f"{name}.csv", index=False, float_format="%.4f")
    save_figures(panel, study, output / "figures")
    print(f"Tabelas e gráficos gravados em {output}")
    return 0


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
