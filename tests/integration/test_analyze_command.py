from pathlib import Path

import pytest
from sqlalchemy import Engine

from credit_monitor.analysis.panel import MissingSeriesError
from credit_monitor.cli import run_analysis


def test_writes_tables_and_figures(populated_engine: Engine, tmp_path: Path) -> None:
    assert run_analysis(populated_engine, tmp_path) == 0

    produced = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.*")}
    assert produced == {
        "tables/stationarity.csv",
        "tables/lags.csv",
        "tables/precedence.csv",
        "figures/overview.png",
        "figures/lags.png",
        "figures/precedence.png",
    }


def test_asks_for_collection_when_the_database_is_empty(engine: Engine, tmp_path: Path) -> None:
    with pytest.raises(MissingSeriesError, match="credit-monitor collect"):
        run_analysis(engine, tmp_path)
