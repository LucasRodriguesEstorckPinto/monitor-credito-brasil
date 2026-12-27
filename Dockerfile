FROM ghcr.io/astral-sh/uv:0.14.0-python3.12-trixie-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev

FROM python:3.12-slim-trixie
RUN useradd --create-home app
WORKDIR /app
COPY --from=build /app ./
COPY .streamlit ./.streamlit
COPY data ./data
COPY reports ./reports
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
CMD ["uvicorn", "--factory", "credit_monitor.api.app:from_settings", "--host", "0.0.0.0", "--port", "8000"]
