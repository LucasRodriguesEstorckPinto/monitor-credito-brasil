from pathlib import Path

import pytest
import streamlit as st
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from streamlit.testing.v1 import AppTest

from credit_monitor.api.app import create_app
from credit_monitor.models.forecasters import HORIZONS
from credit_monitor.storage.repository import ObservationRepository

ROOT = Path(__file__).parents[2]
APP = ROOT / "src/credit_monitor/dashboard/app.py"


def _open(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    st.cache_data.clear()
    api = create_app(ObservationRepository(engine), ROOT / "reports")
    monkeypatch.setattr("credit_monitor.dashboard.client.open_http", lambda: TestClient(api))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_shows_findings_and_latest_values(
    populated_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = _open(populated_engine, monkeypatch)

    assert not page.exception
    assert page.title[0].value == "Quando o endividamento das famílias vira inadimplência?"
    assert len(page.metric) == 6
    assert [tab.label for tab in page.tabs] == [
        "Indicadores",
        "Defasagens",
        "Previsões",
        "Método e fontes",
    ]


def test_every_filter_option_renders(
    populated_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = _open(populated_engine, monkeypatch)

    for position in range(len(page.selectbox)):
        for option in range(len(page.selectbox[position].options)):
            page.selectbox[position].select_index(option).run()
            assert not page.exception
    for horizon in HORIZONS:
        page.radio[0].set_value(horizon).run()
        assert not page.exception


def test_empty_database_shows_what_to_do_instead_of_a_traceback(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = _open(engine, monkeypatch)

    assert not page.exception
    assert "credit-monitor collect" in page.error[0].value
