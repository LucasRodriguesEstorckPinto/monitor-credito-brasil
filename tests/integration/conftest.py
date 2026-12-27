import os
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import Engine, create_engine, text

from credit_monitor.domain.series import CATALOG, Observation
from credit_monitor.storage.repository import ObservationRepository


@pytest.fixture
def engine() -> Iterator[Engine]:
    url = os.environ.get("TEST_DATABASE_URL")
    if url is None:
        pytest.fail("Defina TEST_DATABASE_URL para rodar os testes de integração")
    schema = f"test_{uuid4().hex}"
    admin = create_engine(url)
    with admin.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {schema}"))
    isolated = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        yield isolated
    finally:
        isolated.dispose()
        with admin.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        admin.dispose()


@pytest.fixture
def populated_engine(engine: Engine) -> Engine:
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
    return engine
