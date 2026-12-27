from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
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
from credit_monitor.plotting import (
    BLUE,
    INK,
    MUTED_INK,
    NEUTRAL_MARK,
    ORANGE,
    SHADE,
    add_panel_title,
    add_title,
    format_decimal,
    new_figure,
    style_axis,
)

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
    figure = new_figure(11, 8.4)
    axes = figure.subplots(3, 2, sharex=True).flatten()
    for axis, key in zip(axes, (TARGET, *PREDICTORS), strict=True):
        series = visible[key].dropna()
        axis.axvspan(PANDEMIC[0], PANDEMIC[-1], color=SHADE, lw=0)
        axis.axvline(ACCOUNTING_CHANGE, color=MUTED_INK, lw=1.5, ls=(0, (6, 4)))
        color = ORANGE if key == TARGET else BLUE
        axis.plot(series.index, series, color=color, lw=2, solid_capstyle="round")
        axis.plot(series.index[-1], series.iloc[-1], "o", color=color, ms=6, mec="white", mew=1.5)
        axis.annotate(
            format_decimal(series.iloc[-1], 1),
            (series.index[-1], series.iloc[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=10,
            annotation_clip=False,
        )
        add_panel_title(axis, _LABELS[key], _UNITS[key])
        axis.margins(y=0.15)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        years = range(2012, visible.index[-1].year + 1, 3)
        axis.set_xticks([pd.Timestamp(year, 1, 1) for year in years], [str(y) for y in years])
        style_axis(axis)
    add_title(
        figure,
        "Inadimplência das famílias e seus possíveis antecedentes",
        "Faixa cinza: pandemia (mar/2020 a dez/2021). Linha tracejada: nova regra contábil "
        "(jan/2025), que eleva a inadimplência medida.",
    )
    return figure


def _lags(lags: pd.DataFrame) -> Figure:
    main = lags[lags["scenario"] == "main"]
    figure = new_figure(9.5, 10.5)
    axes = figure.subplots(len(PREDICTORS), 1, sharex=True, sharey=True)
    for axis, key in zip(axes, PREDICTORS, strict=True):
        table = main[main["predictor"] == key]
        axis.axhline(0, color=MUTED_INK, lw=1)
        for passed, color in ((False, NEUTRAL_MARK), (True, BLUE)):
            rows = table[(table["q_value"] < SIGNIFICANCE) == passed]
            axis.vlines(rows["lag"], rows["lower"], rows["upper"], color=color, lw=2)
            axis.plot(rows["lag"], rows["correlation"], "o", color=color, ms=7, mec="white")
            if passed:
                for lag, correlation, upper in zip(
                    *(rows[name].tolist() for name in ("lag", "correlation", "upper")), strict=True
                ):
                    axis.annotate(
                        f"{format_decimal(correlation, 2)} com {lag} "
                        + ("mês" if lag == 1 else "meses"),
                        (lag, upper),
                        xytext=(6, -2),
                        textcoords="offset points",
                        color=INK,
                        fontsize=10,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
                    )
        add_panel_title(axis, _LABELS[key], None)
        axis.set_xticks(range(0, MAX_LAG + 1, 3))
        axis.set_yticks([-0.4, 0, 0.4])
        axis.yaxis.set_major_formatter(lambda value, _: format_decimal(value, 1))
        style_axis(axis)
    axes[-1].set_xlabel(
        "Meses de antecedência do indicador em relação à inadimplência", color=MUTED_INK
    )
    survivors = int((main["q_value"] < SIGNIFICANCE).sum())
    add_title(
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
    figure = new_figure(10.5, 5.6)
    axis = figure.subplots()
    for row, column in np.ndindex(p_values.shape):
        p_value = p_values.item(row, column)
        passed = p_value < SIGNIFICANCE
        axis.barh(row, 0.96, left=column - 0.48, height=0.9, color=BLUE if passed else SHADE, lw=0)
        axis.text(
            column,
            row,
            "< 0,001" if p_value < 0.001 else format_decimal(p_value, 3),
            ha="center",
            va="center",
            color="white" if passed else INK,
            fontsize=11,
        )
    axis.set_xticks(range(len(_SCENARIOS)), list(_SCENARIOS.values()))
    axis.set_yticks(range(len(PREDICTORS)), [_LABELS[key] for key in PREDICTORS])
    axis.invert_yaxis()
    axis.xaxis.tick_top()
    axis.tick_params(length=0, labelsize=10.5, labelcolor=INK)
    axis.spines[:].set_visible(False)
    add_title(
        figure,
        "Quais indicadores ajudam a antecipar a inadimplência",
        "Valor-p do teste de Granger, corrigido para 5 indicadores. Em azul, abaixo de 0,05. "
        "Indica precedência, não causa.",
    )
    return figure
