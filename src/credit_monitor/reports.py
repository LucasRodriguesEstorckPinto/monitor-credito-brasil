from pathlib import Path

import pandas as pd

from credit_monitor.analysis.stationarity import SIGNIFICANCE

_COMMANDS = {
    "stationarity": "analyze",
    "lags": "analyze",
    "precedence": "analyze",
    "forecasts": "evaluate",
    "accuracy": "evaluate",
    "indicator_value": "evaluate",
}


class ReportNotFoundError(Exception):
    pass


def write_tables(directory: Path, tables: dict[str, pd.DataFrame]) -> None:
    (directory / "tables").mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(_path(directory, name), index=False, float_format="%.4f")


def read_table(directory: Path, name: str) -> pd.DataFrame:
    try:
        return pd.read_csv(_path(directory, name))
    except FileNotFoundError as error:
        raise ReportNotFoundError(
            f"Tabela {name} não encontrada. Rode antes: credit-monitor {_COMMANDS[name]}"
        ) from error


def read_lags(directory: Path, scenario: str) -> pd.DataFrame:
    table = read_table(directory, "lags").query("scenario == @scenario")
    return table.assign(significant=table["q_value"] < SIGNIFICANCE)


def read_precedence(directory: Path, scenario: str) -> pd.DataFrame:
    table = read_table(directory, "precedence").query("scenario == @scenario")
    return table.assign(significant=table["adjusted_p_value"] < SIGNIFICANCE)


def read_accuracy(directory: Path, period: str) -> pd.DataFrame:
    table = read_table(directory, "accuracy").query("period == @period")
    significant = table["adjusted_p_value"] < SIGNIFICANCE
    return table.assign(better_than_naive=significant & (table["gain_over_naive"] > 0))


def _path(directory: Path, name: str) -> Path:
    return directory / "tables" / f"{name}.csv"
