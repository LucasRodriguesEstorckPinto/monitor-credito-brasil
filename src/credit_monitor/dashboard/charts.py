import altair as alt
import pandas as pd

from credit_monitor import labels
from credit_monitor.analysis.study import ACCOUNTING_CHANGE, MAX_LAG, PANDEMIC, TARGET
from credit_monitor.models.evaluation import BASELINE, FIRST_TARGET
from credit_monitor.plotting import BLUE, MUTED_INK, NEUTRAL_MARK, ORANGE, SHADE

_LOCALE = alt.Locale(
    number=alt.NumberLocale(decimal=",", thousands=".", grouping=[3], currency=["R$ ", ""])
)
_MONTH = "%m/%Y"
_OBSERVED = "Observado"


def history(panel: pd.DataFrame, key: str) -> alt.LayerChart:
    data = panel[["month", key]].dropna().rename(columns={key: "value"})
    span = [panel["month"].min(), panel["month"].max()]
    color = ORANGE if key == TARGET else BLUE
    x = alt.X("month:T", title=None, axis=_year_axis(), scale=alt.Scale(domain=span))
    y = alt.Y(
        "value:Q",
        title=None,
        scale=alt.Scale(zero=False),
        axis=alt.Axis(format=".1f", minExtent=36),
    )
    tooltip = [
        alt.Tooltip("month:T", title="Mês", format=_MONTH),
        alt.Tooltip("value:Q", title=labels.INDICATORS[key], format=".2f"),
    ]
    line = alt.Chart(data).mark_line(color=color, strokeWidth=2).encode(x=x, y=y)
    title = alt.Title(labels.INDICATORS[key], subtitle=labels.UNITS[key], anchor="start")
    return _layered(
        [_pandemic(), _accounting_change(), line, *_hover(line, tooltip, color)], title, height=230
    )


def lag_profile(lags: pd.DataFrame, predictor: str) -> alt.LayerChart:
    data = lags[lags["predictor"] == predictor].assign(
        result=lambda table: table["significant"].map(
            {True: "Significativa", False: "Não significativa"}
        )
    )
    color = alt.Color(
        "result:N",
        title=None,
        scale=alt.Scale(domain=["Significativa", "Não significativa"], range=[BLUE, NEUTRAL_MARK]),
        legend=alt.Legend(orient="top"),
    )
    x = alt.X(
        "lag:Q",
        title="Meses de antecedência do indicador",
        axis=alt.Axis(values=list(range(0, MAX_LAG + 1, 3)), grid=False, format="d"),
        scale=alt.Scale(domain=[-0.5, MAX_LAG + 0.5]),
    )
    y_scale = alt.Scale(domain=[-0.6, 0.6])
    tooltip = [
        alt.Tooltip("lag:Q", title="Meses de antecedência"),
        alt.Tooltip("correlation:Q", title="Correlação", format=".2f"),
        alt.Tooltip("lower:Q", title="IC 95%, mínimo", format=".2f"),
        alt.Tooltip("upper:Q", title="IC 95%, máximo", format=".2f"),
        alt.Tooltip("q_value:Q", title="Valor q", format=".3f"),
    ]
    base = alt.Chart(data).encode(x=x, color=color, tooltip=tooltip)
    interval = base.mark_rule(strokeWidth=2).encode(
        y=alt.Y(
            "lower:Q",
            title="Correlação",
            scale=y_scale,
            axis=alt.Axis(format=".1f", values=[-0.4, 0, 0.4]),
        ),
        y2="upper:Q",
    )
    points = base.mark_point(filled=True, size=80, opacity=1).encode(
        y=alt.Y("correlation:Q", scale=y_scale)
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=MUTED_INK).encode(y="y:Q")
    title = alt.Title(f"{labels.INDICATORS[predictor]} e inadimplência", anchor="start")
    return _layered([zero, interval, points], title, height=320)


def forecast_history(forecasts: pd.DataFrame, model: str) -> alt.LayerChart:
    shown = forecasts[forecasts["target_month"] >= FIRST_TARGET]
    observed = shown.loc[shown["model"] == BASELINE, ["target_month", "actual"]].dropna()
    lines = [observed.rename(columns={"actual": "value"}).assign(line=_OBSERVED)]
    for key in (BASELINE, model):
        predicted = shown.loc[shown["model"] == key, ["target_month", "forecast"]]
        lines.append(
            predicted.rename(columns={"forecast": "value"}).assign(line=labels.MODELS[key])
        )
    data = pd.concat(lines, ignore_index=True)
    color = alt.Color(
        "line:N",
        title=None,
        sort=None,
        scale=alt.Scale(
            domain=[_OBSERVED, labels.MODELS[BASELINE], labels.MODELS[model]],
            range=[ORANGE, NEUTRAL_MARK, BLUE],
        ),
        legend=alt.Legend(orient="top"),
    )
    line = (
        alt.Chart(data)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("target_month:T", title=None, axis=_year_axis()),
            y=alt.Y(
                "value:Q",
                title="% da carteira",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=".1f"),
            ),
            color=color,
        )
    )
    tooltip = [
        alt.Tooltip("target_month:T", title="Mês", format=_MONTH),
        alt.Tooltip("line:N", title="Série"),
        alt.Tooltip("value:Q", title="%", format=".2f"),
    ]
    points = line.mark_point(filled=True, size=60, opacity=0).encode(tooltip=tooltip)
    title = alt.Title("Inadimplência observada e prevista", anchor="start")
    return _layered([_accounting_change(), line, points], title, height=320)


def errors_by_model(accuracy: pd.DataFrame, horizon: int, model: str) -> alt.LayerChart:
    data = accuracy[accuracy["horizon"] == horizon].assign(
        label=lambda table: table["model"].map(labels.MODELS)
    )
    reference = data[data["model"] == BASELINE]
    y = alt.Y("label:N", title=None, sort=list(labels.MODELS.values()), axis=_label_axis())
    x = alt.X("mae:Q", title=None, axis=None)
    tooltip = [
        alt.Tooltip("label:N", title="Modelo"),
        alt.Tooltip("mae:Q", title="Erro médio (p.p.)", format=".3f"),
        alt.Tooltip("gain_over_naive:Q", title="Ganho sobre repetir o último", format="+.1%"),
        alt.Tooltip("adjusted_p_value:Q", title="Valor p ajustado", format=".3f"),
    ]
    base = alt.Chart(data).encode(x=x, y=y, tooltip=tooltip)
    bars = base.mark_bar(height={"band": 0.6}, cornerRadiusEnd=4).encode(
        color=alt.condition(alt.datum.model == model, alt.value(BLUE), alt.value(NEUTRAL_MARK))
    )
    text = alt.Text("mae:Q", format=".2f")
    halo = base.mark_text(align="left", dx=6, stroke="white", strokeWidth=5).encode(text=text)
    values = base.mark_text(align="left", dx=6).encode(text=text)
    rule = alt.Chart(reference).mark_rule(color=MUTED_INK, strokeDash=[6, 4]).encode(x=x)
    title = alt.Title(
        "Erro médio de cada modelo",
        subtitle="Em pontos percentuais. Tracejado: repetir o último valor.",
        anchor="start",
    )
    return _layered([rule, bars, halo, values], title, height=260)


def _hover(line: alt.Chart, tooltip: list[alt.Tooltip], color: str) -> tuple[alt.Chart, alt.Chart]:
    nearest = alt.selection_point(
        nearest=True, on="pointerover", encodings=["x"], empty=False, clear="pointerout"
    )
    guide = (
        line.mark_rule(color=MUTED_INK)
        .encode(
            y=alt.Undefined,
            opacity=alt.condition(nearest, alt.value(0.5), alt.value(0)),
            tooltip=tooltip,
        )
        .add_params(nearest)
    )
    point = line.mark_point(filled=True, size=70, color=color).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0))
    )
    return guide, point


def _pandemic() -> alt.Chart:
    band = pd.DataFrame({"start": [PANDEMIC[0]], "end": [PANDEMIC[-1]]})
    chart: alt.Chart = alt.Chart(band).mark_rect(color=SHADE).encode(x="start:T", x2="end:T")
    return chart


def _accounting_change() -> alt.Chart:
    change = pd.DataFrame({"month": [ACCOUNTING_CHANGE]})
    rule = alt.Chart(change).mark_rule(color=MUTED_INK, strokeDash=[6, 4])
    chart: alt.Chart = rule.encode(x="month:T")
    return chart


def _year_axis() -> alt.Axis:
    return alt.Axis(format="%Y", tickCount="year", grid=False, labelOverlap=True)


def _label_axis() -> alt.Axis:
    return alt.Axis(labelLimit=220, ticks=False, domain=False)


def _layered(layers: list[alt.Chart], title: alt.Title, height: int) -> alt.LayerChart:
    chart: alt.LayerChart = alt.LayerChart(layer=layers, title=title, height=height)
    configured: alt.LayerChart = chart.configure(locale=_LOCALE)
    return configured
