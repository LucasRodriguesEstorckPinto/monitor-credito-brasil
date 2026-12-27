import socket
from pathlib import Path

import httpx
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[2]
HOSTED = ROOT / "src/credit_monitor/dashboard/hosted.py"


@pytest.fixture
def api_url(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{probe.getsockname()[1]}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CREDIT_MONITOR_DATABASE_URL", raising=False)
    monkeypatch.setenv("CREDIT_MONITOR_API_URL", url)
    monkeypatch.setenv("CREDIT_MONITOR_REPORTS_DIRECTORY", str(ROOT / "reports"))
    monkeypatch.setenv("CREDIT_MONITOR_SNAPSHOT_PATH", str(ROOT / "data/snapshot/observations.csv"))
    st.cache_data.clear()
    st.cache_resource.clear()
    return url


def test_serves_the_versioned_data_without_a_database(api_url: str) -> None:
    page = AppTest.from_file(str(HOSTED), default_timeout=30).run()

    assert not page.exception
    assert not page.error
    assert len(page.metric) == 6
    assert httpx.get(f"{api_url}/health").json() == {"status": "ok"}


def test_changing_a_filter_redraws_the_page(api_url: str) -> None:
    page = AppTest.from_file(str(HOSTED), default_timeout=30).run()

    page.selectbox[0].select_index(1).run()

    assert not page.exception
    assert len(page.metric) == 6


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_reports_when_the_api_cannot_start(api_url: str) -> None:
    port = int(api_url.rsplit(":", 1)[1])
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", port))
        occupied.listen()
        page = AppTest.from_file(str(HOSTED), default_timeout=30).run()

    assert "API" in page.exception[0].message
