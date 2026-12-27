import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import OperationalError

from credit_monitor.analysis import charts as analysis_charts
from credit_monitor.analysis.panel import MissingSeriesError, load_panel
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
from credit_monitor.models import charts as model_charts
from credit_monitor.models.backtest import run_backtest
from credit_monitor.models.evaluation import FIRST_TARGET, evaluate, indicator_value
from credit_monitor.pipeline import SeriesOutcome, collect
from credit_monitor.readme import update_readme
from credit_monitor.reports import write_tables
from credit_monitor.storage.repository import ObservationRepository
from credit_monitor.storage.snapshot import export_snapshot, load_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(prog="credit-monitor")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="coleta as séries do Banco Central e do IBGE")
    for name, description in (
        ("analyze", "gera as tabelas e os gráficos de defasagem"),
        ("evaluate", "compara os modelos de previsão com os baselines"),
    ):
        report = commands.add_parser(name, help=description)
        report.add_argument("--output", type=Path)
    commands.add_parser("load-snapshot", help="carrega no banco os dados versionados")
    commands.add_parser("export-snapshot", help="grava os dados do banco para versionar")
    commands.add_parser("update-readme", help="atualiza os resultados citados no README")
    arguments = parser.parse_args()

    settings = Settings()
    engine = create_engine(settings.database_url.get_secret_value())
    try:
        return _run(arguments, settings, engine)
    except OperationalError as error:
        reason = str(error.orig).splitlines()[0]
        print(f"Banco de dados indisponível: {reason}", file=sys.stderr)
        return 1
    except MissingSeriesError as error:
        print(error, file=sys.stderr)
        return 1


def _run(arguments: argparse.Namespace, settings: Settings, engine: Engine) -> int:
    match arguments.command:
        case "collect":
            with httpx.Client(timeout=settings.http_timeout_seconds) as http:
                return run_collection(settings, engine, http)
        case "analyze":
            return run_analysis(engine, arguments.output or settings.reports_directory)
        case "evaluate":
            return run_evaluation(engine, arguments.output or settings.reports_directory)
        case "load-snapshot":
            print(f"{load_snapshot(engine, settings.snapshot_path)} observações carregadas")
        case "export-snapshot":
            print(f"{export_snapshot(engine, settings.snapshot_path)} observações exportadas")
        case "update-readme":
            update_readme(Path("README.md"), settings.reports_directory)
    return 0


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
    panel = _load_panel(engine)
    study = run_study(panel)
    write_tables(
        output,
        {"stationarity": study.stationarity, "lags": study.lags, "precedence": study.precedence},
    )
    analysis_charts.save_figures(panel, study, output / "figures")
    print(f"Tabelas e gráficos gravados em {output}")
    return 0


def run_evaluation(engine: Engine, output: Path) -> int:
    panel = _load_panel(engine)
    forecasts = run_backtest(panel, FIRST_TARGET)
    accuracy = evaluate(forecasts)
    write_tables(
        output,
        {
            "forecasts": forecasts,
            "accuracy": accuracy,
            "indicator_value": indicator_value(forecasts),
        },
    )
    model_charts.save_figures(forecasts, accuracy, output / "figures")
    print(f"Tabelas e gráficos gravados em {output}")
    return 0


def _load_panel(engine: Engine) -> pd.DataFrame:
    repository = ObservationRepository(engine)
    repository.create_schema()
    return load_panel(repository.latest)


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
