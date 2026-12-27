from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from credit_monitor.analysis.stationarity import SIGNIFICANCE
from credit_monitor.analysis.study import ACCOUNTING_CHANGE
from credit_monitor.models.evaluation import BASELINE, FIRST_TARGET
from credit_monitor.models.forecasters import HORIZONS, MODELS
from credit_monitor.plotting import (
    BLUE,
    INK,
    MUTED_INK,
    NEUTRAL_MARK,
    ORANGE,
    add_panel_title,
    add_title,
    format_decimal,
    new_figure,
    style_axis,
)

_LABELS = {
    "naive": "Repete o último valor",
    "seasonal_naive": "Repete o ano anterior",
    "sarima_history": "SARIMA, só histórico",
    "sarimax_indicators": "SARIMA + indicadores",
    "ridge_history": "Ridge, só histórico",
    "ridge_indicators": "Ridge + indicadores",
}
_SHOWN_HORIZON = 3


def save_figures(forecasts: pd.DataFrame, accuracy: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figures = {"accuracy": _accuracy(accuracy), "forecasts": _forecasts(forecasts)}
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.png", dpi=160, facecolor="white")


def _accuracy(accuracy: pd.DataFrame) -> Figure:
    main = accuracy[accuracy["period"] == "main"]
    better = main[(main["adjusted_p_value"] < SIGNIFICANCE) & (main["gain_over_naive"] > 0)]
    figure = new_figure(11, 7)
    axes = figure.subplots(2, 2, sharex=True, sharey=True).flatten()
    for axis, horizon in zip(axes, HORIZONS, strict=True):
        errors = main[main["horizon"] == horizon].set_index("model")["mae"]
        winners = set(better.loc[better["horizon"] == horizon, "model"])
        for position, model in enumerate(MODELS):
            error = float(errors[model])
            color = ORANGE if model == BASELINE else BLUE if model in winners else NEUTRAL_MARK
            axis.barh(position, error, height=0.62, color=color)
            axis.annotate(
                format_decimal(error, 2),
                (error, position),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
        axis.axvline(float(errors[BASELINE]), color=MUTED_INK, lw=1.5, ls=(0, (6, 4)), zorder=0)
        axis.set_yticks(range(len(MODELS)), [_LABELS[model] for model in MODELS])
        add_panel_title(
            axis, f"{horizon} {'mês' if horizon == 1 else 'meses'} após o último dado", None
        )
        style_axis(axis)
        axis.grid(visible=False)
        axis.set_xticks([])
        axis.tick_params(axis="y", labelsize=10, labelcolor=INK)
        axis.margins(x=0.12)
    axes[0].invert_yaxis()
    verdict = (
        "Nenhum modelo a supera com significância estatística."
        if better.empty
        else "Em azul, os modelos que a superam com significância estatística."
    )
    add_title(
        figure,
        "Erro médio ao prever a inadimplência",
        "Em pontos percentuais, 72 meses-alvo (jan/2019 a dez/2024), por distância do último dado "
        "publicado. Menor é melhor.\nEm laranja e na linha tracejada, a referência: repetir o "
        f"último valor. {verdict}",
    )
    return figure


def _forecasts(forecasts: pd.DataFrame) -> Figure:
    shown = forecasts[
        (forecasts["horizon"] == _SHOWN_HORIZON) & (forecasts["target_month"] >= FIRST_TARGET)
    ].pivot(index="target_month", columns="model", values="forecast")
    actual = forecasts.drop_duplicates("target_month").set_index("target_month")["actual"]
    figure = new_figure(11, 5.4)
    axis = figure.subplots()
    axis.axvline(ACCOUNTING_CHANGE, color=MUTED_INK, lw=1.5, ls=(0, (6, 4)))  # type: ignore[arg-type]
    axis.plot(
        shown.index, shown[BASELINE], color=ORANGE, lw=2, label=f"Previsto: {_LABELS[BASELINE]}"
    )
    axis.plot(
        shown.index,
        shown["ridge_indicators"],
        color=BLUE,
        lw=2,
        label=f"Previsto: {_LABELS['ridge_indicators']}",
    )
    observed = actual.reindex(shown.index)
    axis.plot(observed.index, observed, color=INK, lw=2.4, label="Observado")
    axis.legend(frameon=False, loc="upper left", fontsize=10, labelcolor=INK)
    axis.yaxis.set_major_formatter(lambda value, _: format_decimal(value, 1))
    style_axis(axis)
    add_title(
        figure,
        f"Inadimplência observada e prevista {_SHOWN_HORIZON} meses após o último dado publicado",
        "% da carteira de pessoas físicas. Cada previsão usa só o que já estava publicado. "
        "Linha tracejada: nova regra contábil (jan/2025).",
    )
    return figure
