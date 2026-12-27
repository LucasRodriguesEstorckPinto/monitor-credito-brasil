from pathlib import Path

from credit_monitor import labels
from credit_monitor.findings import (
    describe_association,
    describe_forecasting,
    describe_precedence,
    format_months,
)
from credit_monitor.models.evaluation import BASELINE
from credit_monitor.models.forecasters import HORIZONS
from credit_monitor.plotting import format_decimal
from credit_monitor.reports import read_accuracy, read_lags, read_precedence


def update_readme(path: Path, reports: Path) -> None:
    path.write_text(replace_blocks(path.read_text(), render_blocks(reports)))


def replace_blocks(text: str, blocks: dict[str, str]) -> str:
    for name, content in blocks.items():
        start, end = f"<!-- gerado:{name} -->", f"<!-- /gerado:{name} -->"
        before, opening, rest = text.partition(start)
        _, closing, after = rest.partition(end)
        if not (opening and closing):
            raise ValueError(f"Marcador ausente: {name}")
        text = f"{before}{start}\n{content}\n{end}{after}"
    return text


def render_blocks(reports: Path) -> dict[str, str]:
    return {"achados": _findings(reports), "erros": _errors(reports)}


def _findings(reports: Path) -> str:
    association = describe_association(
        read_lags(reports, "main"), read_lags(reports, "without_pandemic")
    )
    return "\n".join(
        f"- {finding}"
        for finding in (
            association,
            describe_precedence(read_precedence(reports, "main")),
            describe_forecasting(read_accuracy(reports, "main")),
        )
    )


def _errors(reports: Path) -> str:
    accuracy = read_accuracy(reports, "main").set_index(["model", "horizon"])["mae"]
    header = ["Modelo", *(format_months(horizon) for horizon in HORIZONS)]
    lines = [_row(header), _row(["---", *("---:" for _ in HORIZONS)])]
    for model, label in labels.MODELS.items():
        name = f"**{label}** (referência)" if model == BASELINE else label
        values = [format_decimal(float(accuracy[model, horizon]), 2) for horizon in HORIZONS]
        lines.append(_row([name, *values]))
    return "\n".join(lines)


def _row(cells: list[str]) -> str:
    return f"| {' | '.join(cells)} |"
