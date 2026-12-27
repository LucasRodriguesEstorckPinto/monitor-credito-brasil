from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from psycopg.errors import UndefinedTable
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError, ProgrammingError

from credit_monitor.analysis.panel import MissingSeriesError, load_panel
from credit_monitor.analysis.stationarity import SIGNIFICANCE
from credit_monitor.api.schemas import (
    Accuracy,
    Forecast,
    Health,
    Horizon,
    LagCorrelation,
    MonthlyIndicators,
    Period,
    Precedence,
    ScenarioKey,
    SeriesSummary,
)
from credit_monitor.config import Settings
from credit_monitor.domain.series import CATALOG, SgsLocator, SidraLocator
from credit_monitor.reports import ReportNotFoundError, read_table
from credit_monitor.storage.repository import ObservationRepository

Record = dict[str, object]


def from_settings() -> FastAPI:
    settings = Settings()
    engine = create_engine(settings.database_url.get_secret_value(), pool_pre_ping=True)
    return create_app(engine, settings.reports_directory)


def create_app(engine: Engine, reports: Path) -> FastAPI:
    app = FastAPI(
        title="Monitor de crédito no Brasil",
        description="Séries do Banco Central e do IBGE, defasagens e previsões da inadimplência.",
        docs_url="/",
    )
    repository = ObservationRepository(engine)

    @app.exception_handler(OperationalError)
    def database_unavailable(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse({"detail": "Banco de dados indisponível"}, status_code=503)

    @app.exception_handler(ProgrammingError)
    def schema_not_created(_: Request, error: ProgrammingError) -> JSONResponse:
        if not isinstance(error.orig, UndefinedTable):
            raise error
        return JSONResponse(
            {"detail": "Banco sem tabelas. Rode antes: credit-monitor collect"}, status_code=503
        )

    @app.exception_handler(MissingSeriesError)
    @app.exception_handler(ReportNotFoundError)
    def data_not_ready(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.get("/health")
    def health() -> Health:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return Health()

    @app.get("/series")
    def series() -> list[SeriesSummary]:
        summaries = []
        for definition in CATALOG:
            observations = repository.latest(definition.key)
            if not observations:
                raise MissingSeriesError([definition.key])
            source, url = _source(definition.locator)
            summaries.append(
                SeriesSummary(
                    key=definition.key,
                    name=definition.name,
                    unit=definition.unit,
                    source=source,
                    source_url=url,
                    last_month=observations[-1].month,
                    last_value=float(observations[-1].value),
                )
            )
        return summaries

    @app.get("/panel", response_model=list[MonthlyIndicators])
    def panel() -> list[Record]:
        months = load_panel(repository.latest)
        return _records(months.rename_axis("month").reset_index())

    @app.get("/lags", response_model=list[LagCorrelation])
    def lags(scenario: ScenarioKey = "main") -> list[Record]:
        table = read_table(reports, "lags").query("scenario == @scenario")
        return _records(table.assign(significant=table["q_value"] < SIGNIFICANCE))

    @app.get("/precedence", response_model=list[Precedence])
    def precedence(scenario: ScenarioKey = "main") -> list[Record]:
        table = read_table(reports, "precedence").query("scenario == @scenario")
        return _records(table.assign(significant=table["adjusted_p_value"] < SIGNIFICANCE))

    @app.get("/accuracy", response_model=list[Accuracy])
    def accuracy(period: Period = "main") -> list[Record]:
        table = read_table(reports, "accuracy").query("period == @period")
        better = (table["adjusted_p_value"] < SIGNIFICANCE) & (table["gain_over_naive"] > 0)
        return _records(table.assign(better_than_naive=better))

    @app.get("/forecasts", response_model=list[Forecast])
    def forecasts(horizon: Horizon) -> list[Record]:
        table = read_table(reports, "forecasts")
        return _records(table[table["horizon"] == horizon])

    @app.get("/forecasts/latest", response_model=list[Forecast])
    def latest_forecasts() -> list[Record]:
        table = read_table(reports, "forecasts")
        return _records(table[table["base"] == table["base"].max()])

    return app


def _source(locator: SgsLocator | SidraLocator) -> tuple[str, str]:
    match locator:
        case SgsLocator(code):
            return (
                f"Banco Central, SGS {code}",
                f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json",
            )
        case SidraLocator(table, variable):
            return (
                f"IBGE, SIDRA tabela {table}, variável {variable}",
                f"https://sidra.ibge.gov.br/tabela/{table}",
            )


def _records(table: pd.DataFrame) -> list[Record]:
    nullable = table.astype(object).where(table.notna(), None)
    return [{str(key): value for key, value in row.items()} for row in nullable.to_dict("records")]
