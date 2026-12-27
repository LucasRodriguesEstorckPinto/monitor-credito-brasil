import time
from threading import Thread

import streamlit as st
import uvicorn

from credit_monitor.api.app import create_app
from credit_monitor.config import DashboardSettings, PublishedDataSettings
from credit_monitor.dashboard import app
from credit_monitor.storage.snapshot import SnapshotReader


@st.cache_resource(show_spinner="Iniciando")
def start_api() -> None:
    data = PublishedDataSettings()
    url = DashboardSettings().api_url
    api = create_app(SnapshotReader(data.snapshot_path), data.reports_directory)
    server = uvicorn.Server(
        uvicorn.Config(api, host="127.0.0.1", port=url.port or 8000, log_level="warning")
    )
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError(f"A API não iniciou em {url}")
        time.sleep(0.05)


if __name__ == "__main__":
    start_api()
    app.main()
