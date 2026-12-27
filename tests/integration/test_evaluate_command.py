from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine

from credit_monitor.cli import run_evaluation
from credit_monitor.models.forecasters import HORIZONS, MODELS

from .test_analyze_command import _populate


def _fake_backtest(panel: pd.DataFrame, first_target: pd.Timestamp) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    months = pd.date_range(first_target, "2026-12-01", freq="MS")
    frames = []
    for model in MODELS:
        for horizon in HORIZONS:
            actual = np.where(months <= pd.Timestamp("2026-10-01"), 4.0, np.nan)
            frames.append(
                pd.DataFrame(
                    {
                        "base": months - pd.DateOffset(months=horizon),
                        "horizon": horizon,
                        "target_month": months,
                        "model": model,
                        "forecast": 4 + rng.normal(size=len(months)),
                        "actual": actual,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def test_writes_tables_and_figures(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _populate(engine)
    monkeypatch.setattr("credit_monitor.cli.run_backtest", _fake_backtest)

    assert run_evaluation(engine, tmp_path) == 0

    produced = {path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*.*")}
    assert produced == {
        "tables/forecasts.csv",
        "tables/accuracy.csv",
        "tables/indicator_value.csv",
        "figures/accuracy.png",
        "figures/forecasts.png",
    }
    assert pd.read_csv(tmp_path / "tables/forecasts.csv")["actual"].isna().any()


def test_asks_for_collection_when_the_database_is_empty(
    engine: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_evaluation(engine, tmp_path) == 1
    assert "credit-monitor collect" in capsys.readouterr().err
