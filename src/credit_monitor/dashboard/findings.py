import pandas as pd

from credit_monitor import labels
from credit_monitor.plotting import format_decimal

_DEBT = "household_debt"


def describe_association(main: pd.DataFrame, without_pandemic: pd.DataFrame) -> str:
    leading = _significant_leads(main)
    if leading.empty:
        return (
            "Nenhuma defasagem do endividamento tem relação estatisticamente significativa "
            "com a inadimplência."
        )
    strongest = leading.sort_values("correlation", key=abs).iloc[-1]
    lag, correlation = int(strongest["lag"]), float(strongest["correlation"])
    direction = "na mesma direção" if correlation > 0 else "na direção oposta"
    robust = lag in _significant_leads(without_pandemic)["lag"].tolist()
    robustness = (
        "A relação se mantém sem os meses de pandemia."
        if robust
        else "Sem os meses de pandemia, a relação deixa de ser significativa."
    )
    return (
        f"Variações do endividamento antecipam variações da inadimplência {direction}, com "
        f"**{format_months(lag)} de antecedência** (correlação de "
        f"{format_decimal(correlation, 2)}). {robustness}"
    )


def describe_forecasting(accuracy: pd.DataFrame) -> str:
    winners = accuracy.loc[accuracy["better_than_naive"], "model"].unique()
    if len(winners) == 0:
        return (
            "**Nenhum modelo supera**, com significância estatística, a regra de repetir o "
            "último valor publicado."
        )
    names = ", ".join(labels.MODELS[model] for model in winners)
    return (
        "Em ao menos um horizonte, superam com significância estatística a regra de repetir o "
        f"último valor publicado: **{names}**."
    )


def format_months(count: int) -> str:
    return f"{count} {'mês' if count == 1 else 'meses'}"


def _significant_leads(lags: pd.DataFrame) -> pd.DataFrame:
    return lags[(lags["predictor"] == _DEBT) & (lags["lag"] > 0) & lags["significant"]]
