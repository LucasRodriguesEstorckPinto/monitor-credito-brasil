from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.ticker import MaxNLocator

from credit_monitor.analysis.stationarity import SIGNIFICANCE
from credit_monitor.analysis.study import (
    ACCOUNTING_CHANGE,
    MAX_LAG,
    PANDEMIC,
    PREDICTORS,
    TARGET,
    Study,
)

_INK = "#191919"
_MUTED_INK = "#666666"
_GRID = "#e6e6e6"
_NEUTRAL_MARK = "#b3b3b3"
_BLUE = "#257de0"
_ORANGE = "#f47230"
_SHADE = "#efefef"

_LABELS = {
    TARGET: "Inadimplência, pessoas físicas",
    "household_debt": "Endividamento",
    "debt_service_ratio": "Comprometimento de renda",
    "selic_rate": "Selic",
    "ipca_12m": "IPCA em 12 meses",
    "unemployment_rate": "Desocupação",
}
_UNITS = {
    TARGET: "% da carteira",
    "household_debt": "% da renda em 12 meses",
    "debt_service_ratio": "% da renda mensal",
    "selic_rate": "% ao ano",
    "ipca_12m": "%",
    "unemployment_rate": "% da força de trabalho",
}
_SCENARIOS = {
    "main": "Principal\n(até dez/2024)",
    "free_credit": "Só recursos\nlivres",
    "without_pandemic": "Sem a\npandemia",
    "free_credit_without_pandemic": "Livres, sem\na pandemia",
    "through_latest": "Incluindo\n2025 em diante",
}


def save_figures(panel: pd.DataFrame, study: Study, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figures = {
        "overview": _overview(panel),
        "lags": _lags(study.lags),
        "precedence": _precedence(study.precedence),
    }
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.png", dpi=160, facecolor="white")


def _overview(panel: pd.DataFrame) -> Figure:
    visible = panel.loc["2011-03-01":]
    figure = _figure(11, 8.4)
    axes = figure.subplots(3, 2, sharex=True).flatten()
    for axis, key in zip(axes, (TARGET, *PREDICTORS), strict=True):
        series = visible[key].dropna()
        axis.axvspan(PANDEMIC[0], PANDEMIC[-1], color=_SHADE, lw=0)
        axis.axvline(ACCOUNTING_CHANGE, color=_MUTED_INK, lw=1.5, ls=(0, (6, 4)))
        color = _ORANGE if key == TARGET else _BLUE
        axis.plot(series.index, series, color=color, lw=2, solid_capstyle="round")
        axis.plot(series.index[-1], series.iloc[-1], "o", color=color, ms=6, mec="white", mew=1.5)
        axis.annotate(
            _decimal(series.iloc[-1], 1),
            (series.index[-1], series.iloc[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=_INK,
            fontsize=10,
            annotation_clip=False,
        )
        _panel_title(axis, _LABELS[key], _UNITS[key])
        axis.margins(y=0.15)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        years = range(2012, visible.index[-1].year + 1, 3)
        axis.set_xticks([pd.Timestamp(year, 1, 1) for year in years], [str(y) for y in years])
        _style(axis)
    _title(
        figure,
        "Inadimplência das famílias e seus possíveis antecedentes",
        "Faixa cinza: pandemia (mar/2020 a dez/2021). Linha tracejada: nova regra contábil "
        "(jan/2025), que eleva a inadimplência medida.",
    )
    return figure


def _lags(lags: pd.DataFrame) -> Figure:
    main = lags[lags["scenario"] == "main"]
    figure = _figure(9.5, 10.5)
    axes = figure.subplots(len(PREDICTORS), 1, sharex=True, sharey=True)
    for axis, key in zip(axes, PREDICTORS, strict=True):
        table = main[main["predictor"] == key]
        axis.axhline(0, color=_MUTED_INK, lw=1)
        for passed, color in ((False, _NEUTRAL_MARK), (True, _BLUE)):
            rows = table[(table["q_value"] < SIGNIFICANCE) == passed]
            axis.vlines(rows["lag"], rows["lower"], rows["upper"], color=color, lw=2)
            axis.plot(rows["lag"], rows["correlation"], "o", color=color, ms=7, mec="white")
            if passed:
                for lag, correlation, upper in zip(
                    *(rows[name].tolist() for name in ("lag", "correlation", "upper")), strict=True
                ):
                    axis.annotate(
                        f"{_decimal(correlation, 2)} com {lag} " + ("mês" if lag == 1 else "meses"),
                        (lag, upper),
                        xytext=(6, -2),
                        textcoords="offset points",
                        color=_INK,
                        fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                    )
        _panel_title(axis, _LABELS[key], None)
        axis.set_xticks(range(0, MAX_LAG + 1, 3))
        axis.set_yticks([-0.4, 0, 0.4])
        axis.yaxis.set_major_formatter(lambda value, _: _decimal(value, 1))
        _style(axis)
    axes[-1].set_xlabel(
        "Meses de antecedência do indicador em relação à inadimplência", color=_MUTED_INK
    )
    survivors = int((main["q_value"] < SIGNIFICANCE).sum())
    _title(
        figure,
        "Quantos meses antes cada indicador se move com a inadimplência",
        f"Correlação entre variações mensais, até dez/2024, com intervalo de 95%. Em azul, "
        f"o que resiste à\ncorreção para {len(main)} testes ({survivors} de {len(main)}).",
    )
    return figure


def _precedence(precedence: pd.DataFrame) -> Figure:
    forward = precedence[precedence["direction"] == "predictor_to_delinquency"]
    p_values = (
        forward.pivot(index="predictor", columns="scenario", values="adjusted_p_value")
        .loc[list(PREDICTORS), list(_SCENARIOS)]
        .to_numpy(dtype=float)
    )
    figure = _figure(10.5, 5.6)
    axis = figure.subplots()
    for row, column in np.ndindex(p_values.shape):
        p_value = p_values.item(row, column)
        passed = p_value < SIGNIFICANCE
        axis.barh(
            row, 0.96, left=column - 0.48, height=0.9, color=_BLUE if passed else _SHADE, lw=0
        )
        axis.text(
            column,
            row,
            "< 0,001" if p_value < 0.001 else _decimal(p_value, 3),
            ha="center",
            va="center",
            color="white" if passed else _INK,
            fontsize=11,
        )
    axis.set_xticks(range(len(_SCENARIOS)), list(_SCENARIOS.values()))
    axis.set_yticks(range(len(PREDICTORS)), [_LABELS[key] for key in PREDICTORS])
    axis.invert_yaxis()
    axis.xaxis.tick_top()
    axis.tick_params(length=0, labelsize=10.5, labelcolor=_INK)
    axis.spines[:].set_visible(False)
    _title(
        figure,
        "Quais indicadores ajudam a antecipar a inadimplência",
        "Valor-p do teste de Granger, corrigido para 5 indicadores. Em azul, abaixo de 0,05. "
        "Indica precedência, não causa.",
    )
    return figure


def _figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure


def _title(figure: Figure, title: str, subtitle: str) -> None:
    height = figure.get_figheight()
    top = 1 - (0.95 + 0.2 * subtitle.count("\n")) / height
    figure.set_layout_engine(
        ConstrainedLayoutEngine(rect=(0.01, 0.01, 0.96, top - 0.01), h_pad=0.1, w_pad=0.12)
    )
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=15, weight="bold", color=_INK, va="top")
    figure.text(0.02, 1 - 0.52 / height, subtitle, fontsize=10, color=_MUTED_INK, va="top")


def _panel_title(axis: Axes, name: str, unit: str | None) -> None:
    axis.set_title(name, loc="left", fontsize=11, weight="bold", color=_INK)
    if unit is not None:
        axis.set_title(unit, loc="right", fontsize=9, color=_MUTED_INK)


def _style(axis: Axes) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(_GRID)
    axis.grid(axis="y", color=_GRID, lw=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelsize=9, labelcolor=_MUTED_INK)


def _decimal(value: float, places: int) -> str:
    return f"{value:.{places}f}".replace(".", ",")
