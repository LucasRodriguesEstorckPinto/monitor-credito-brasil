from pathlib import Path

import pandas as pd
import pytest

from credit_monitor.reports import ReportNotFoundError, read_table, write_tables


def test_reads_back_what_was_written(tmp_path: Path) -> None:
    table = pd.DataFrame({"model": ["naive", "ridge"], "mae": [0.1234, None]})

    write_tables(tmp_path, {"accuracy": table})

    pd.testing.assert_frame_equal(read_table(tmp_path, "accuracy"), table)


@pytest.mark.parametrize(
    ("table", "command"),
    [("lags", "credit-monitor analyze"), ("forecasts", "credit-monitor evaluate")],
)
def test_missing_table_says_which_command_creates_it(
    tmp_path: Path, table: str, command: str
) -> None:
    with pytest.raises(ReportNotFoundError, match=command):
        read_table(tmp_path, table)
