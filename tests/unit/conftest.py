import numpy as np
import pandas as pd
import pytest

from credit_monitor.analysis.study import PREDICTORS, TARGET


@pytest.fixture(scope="session")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    index = pd.date_range("2010-01-01", "2021-12-01", freq="MS")
    columns = [TARGET, *PREDICTORS]
    changes = rng.normal(scale=0.1, size=(len(index), len(columns)))
    return pd.DataFrame(5 + changes.cumsum(axis=0), index, columns)
