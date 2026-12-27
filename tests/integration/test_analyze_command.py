from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine

from credit_monitor.cli import run_analysis
from credit_monitor.domain.series import CATALOG, Observation
from credit_monitor.storage.repository import ObservationRepository


def _populate(engine: Engine) -> None:
    repository = ObservationRepository(engine)
    repository.create_schema()
    rng = np.random.default_rng(5)
    months = pd.date_range("2005-01-01", "2026-10-01", freq="MS")
    for series in CATALOG:
        values = 5 + rng.normal(scale=0.1, size=len(months)).cumsum()
        observations = [
            Observation(month.date(), Decimal(str(round(value, 4))))
            for month, value in zip(months, values, strict=True)
        ]
        repository.save(series, observations, datetime(2026, 12, 1, tzinfo=UTC))


def test_writes_tables_and_figures(engine: Engine, tmp_path: Path) -> None:
    _populate(engine)

    assert run_analysis(engine, tmp_path) == 0

    produced = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.*")}
    assert produced == {
        "tables/stationarity.csv",
        "tables/lags.csv",
        "tables/precedence.csv",
        "figures/overview.png",
        "figures/lags.png",
        "figures/precedence.png",
    }


def test_asks_for_collection_when_the_database_is_empty(
    engine: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_analysis(engine, tmp_path) == 1
    assert "credit-monitor collect" in capsys.readouterr().err
