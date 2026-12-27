import pandas as pd
import streamlit as st

from credit_monitor import labels
from credit_monitor.analysis.study import PREDICTORS, TARGET
from credit_monitor.dashboard import charts, client
from credit_monitor.findings import (
    describe_association,
    describe_forecasting,
    format_months,
)
from credit_monitor.models.evaluation import BASELINE
from credit_monitor.models.forecasters import HORIZONS
from credit_monitor.plotting import format_decimal

SCENARIOS = {
    "main": "Principal, até dez/2024",
    "without_pandemic": "Sem a pandemia",
    "free_credit": "Só recursos livres",
    "free_credit_without_pandemic": "Só recursos livres, sem a pandemia",
    "through_latest": "Incluindo 2025 em diante",
}
MONTHS = ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez")


@st.cache_data(ttl=600, show_spinner="Carregando dados")
def fetch(path: str, **filters: str | int) -> pd.DataFrame:
    with client.open_http() as http:
        return client.fetch_table(http, path, **filters)


def month_label(month: pd.Timestamp) -> str:
    return f"{MONTHS[month.month - 1]}/{month.year}"


def p_value_label(value: float) -> str:
    return "< 0,001" if value < 0.001 else format_decimal(value, 3)


def show_summary(panel: pd.DataFrame) -> None:
    st.title("Quando o endividamento das famílias vira inadimplência?")
    association, forecasting = st.columns(2)
    signal = describe_association(fetch("/lags"), fetch("/lags", scenario="without_pandemic"))
    association.markdown(f"**O sinal existe?** {signal}")
    forecasting.markdown(f"**Ele ajuda a prever?** {describe_forecasting(fetch('/accuracy'))}")
    st.caption("Associação estatística não prova causa.")
    cards = [*st.columns(3), *st.columns(3)]
    for column, key in zip(cards, labels.INDICATORS, strict=True):
        show_latest(column, panel, key)


def show_latest(column: st.delta_generator.DeltaGenerator, panel: pd.DataFrame, key: str) -> None:
    values = panel.set_index("month")[key].dropna()
    change = float(values.iloc[-1] - values.iloc[-13])
    column.metric(
        labels.INDICATORS[key],
        f"{format_decimal(float(values.iloc[-1]), 2)}%",
        f"{'+' if change > 0 else ''}{format_decimal(change, 2)} p.p. em 12 meses",
        delta_color="off",
        help=f"{labels.UNITS[key]}, {month_label(values.index[-1])}",
        border=True,
    )


def show_indicators(panel: pd.DataFrame) -> None:
    indicator = st.selectbox("Comparar com", PREDICTORS, format_func=labels.INDICATORS.__getitem__)
    since_target = panel[panel["month"] >= panel.dropna(subset=[TARGET])["month"].min()]
    st.altair_chart(charts.history(since_target, TARGET), width="stretch")
    st.altair_chart(charts.history(since_target, indicator), width="stretch")
    st.caption(
        "Faixa cinza: pandemia. Linha tracejada: nova regra contábil (jan/2025), que elevou a "
        "inadimplência medida."
    )


def show_lags() -> None:
    first, second = st.columns(2)
    predictor = first.selectbox("Indicador", PREDICTORS, format_func=labels.INDICATORS.__getitem__)
    scenario = second.selectbox("Recorte", SCENARIOS, format_func=SCENARIOS.__getitem__)
    st.altair_chart(
        charts.lag_profile(fetch("/lags", scenario=scenario), predictor), width="stretch"
    )
    st.caption(
        "Correlação entre variações mensais, sem sazonalidade e sem a inércia de cada série. "
        "Barras: intervalo de 95%. A significância já considera o número de testes feitos."
    )
    st.subheader("O passado do indicador acrescenta informação?")
    precedence = fetch("/precedence", scenario=scenario)
    leading = precedence[precedence["direction"] == "predictor_to_delinquency"]
    st.dataframe(
        pd.DataFrame(
            {
                "Indicador": leading["predictor"].map(labels.INDICATORS),
                "Meses usados": leading["order"],
                "Valor p ajustado": leading["adjusted_p_value"].map(p_value_label),
                "Significativo": leading["significant"].map({True: "Sim", False: "Não"}),
            }
        ),
        hide_index=True,
    )
    st.caption("Teste de precedência de Granger. Indica ordem no tempo, não causa.")


def show_forecasts() -> None:
    first, second = st.columns(2)
    model = first.selectbox(
        "Modelo",
        [key for key in reversed(labels.MODELS) if key != BASELINE],
        format_func=labels.MODELS.__getitem__,
    )
    horizon = second.radio(
        "Distância do último dado publicado",
        HORIZONS,
        index=1,
        format_func=format_months,
        horizontal=True,
    )
    accuracy = fetch("/accuracy")
    st.altair_chart(
        charts.forecast_history(fetch("/forecasts", horizon=horizon), model), width="stretch"
    )
    errors, upcoming = st.columns(2)
    errors.altair_chart(charts.errors_by_model(accuracy, horizon, model), width="stretch")
    with upcoming:
        show_upcoming(accuracy, model)


def show_upcoming(accuracy: pd.DataFrame, model: str) -> None:
    latest = fetch("/forecasts/latest")
    values = latest.pivot(index="horizon", columns="model", values="forecast")
    months = latest.drop_duplicates("horizon").set_index("horizon")["target_month"]
    errors = accuracy[accuracy["model"] == model].set_index("horizon")["mae"]
    st.markdown(f"**Próximas previsões**, a partir de {month_label(latest['base'].max())}")
    st.dataframe(
        pd.DataFrame(
            {
                "Mês": months.map(month_label),
                labels.MODELS[model]: values[model].map(lambda value: format_decimal(value, 2)),
                labels.MODELS[BASELINE]: values[BASELINE].map(
                    lambda value: format_decimal(value, 2)
                ),
                "Erro médio (p.p.)": errors.map(lambda value: format_decimal(value, 2)),
            }
        ),
        hide_index=True,
    )
    st.caption("Em % da carteira. Erro médio medido de jan/2019 a dez/2024.")


def show_method() -> None:
    st.markdown(
        """
- **Sem informação futura:** cada previsão usa só o que já estava publicado na época.
- **Comparação justa:** todo modelo é comparado com repetir o último valor publicado.
- **Valores revisados:** as fontes só oferecem os números atuais, não os divulgados na época.
- **Quebra em 2025:** a Resolução CMN 4.966 mudou a contabilidade do crédito.
  Por isso, as conclusões usam dados até dez/2024.
- **Associação não é causa:** os testes mostram o que vem antes, não o que provoca.
"""
    )
    series = fetch("/series")
    st.dataframe(
        pd.DataFrame(
            {
                "Série": series["name"],
                "Unidade": series["unit"],
                "Último mês": series["last_month"].map(month_label),
                "Fonte": series["source"],
                "Dados": series["source_url"],
            }
        ),
        hide_index=True,
        column_config={"Dados": st.column_config.LinkColumn(display_text="Abrir")},
    )


def main() -> None:
    st.set_page_config(page_title="Monitor de crédito no Brasil", layout="wide")
    try:
        indicators = fetch("/panel")
        show_summary(indicators)
        history, lags, forecasts, method = st.tabs(
            ["Indicadores", "Defasagens", "Previsões", "Método e fontes"]
        )
        with history:
            show_indicators(indicators)
        with lags:
            show_lags()
        with forecasts:
            show_forecasts()
        with method:
            show_method()
    except client.ApiError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
