import pandas as pd

from credit_monitor.findings import describe_association, describe_forecasting, describe_precedence


def _lags(**significant: tuple[int, float, bool]) -> pd.DataFrame:
    rows = [
        {"predictor": key, "lag": lag, "correlation": correlation, "significant": passed}
        for key, (lag, correlation, passed) in significant.items()
    ]
    return pd.DataFrame(rows)


def test_association_that_disappears_without_the_pandemic() -> None:
    text = describe_association(
        _lags(household_debt=(1, 0.294, True)), _lags(household_debt=(1, 0.2, False))
    )

    assert "1 mês de antecedência" in text
    assert "mesma direção" in text
    assert "0,29" in text
    assert "essa correlação deixa de ser significativa" in text


def test_association_that_survives_without_the_pandemic() -> None:
    lags = _lags(household_debt=(4, -0.31, True))

    text = describe_association(lags, lags)

    assert "4 meses de antecedência" in text
    assert "direção oposta" in text
    assert "se mantém" in text


def test_no_significant_lag_is_reported_as_such() -> None:
    simultaneous = _lags(household_debt=(0, 0.5, True), selic_rate=(2, 0.5, True))

    assert "Nenhuma defasagem" in describe_association(simultaneous, simultaneous)


def _accuracy(**better: bool) -> pd.DataFrame:
    return pd.DataFrame(
        [{"model": model, "horizon": 3, "better_than_naive": won} for model, won in better.items()]
    )


def test_baseline_that_is_not_beaten_is_reported() -> None:
    text = describe_forecasting(_accuracy(naive=False, ridge_indicators=False))

    assert "Nenhum modelo" in text


def test_models_that_beat_the_baseline_are_named() -> None:
    text = describe_forecasting(_accuracy(naive=False, ridge_indicators=True, sarima_history=False))

    assert "Ridge + indicadores" in text
    assert "SARIMA" not in text


def _precedence(**significant: bool) -> pd.DataFrame:
    rows = [
        {"predictor": key, "direction": "predictor_to_delinquency", "significant": passed}
        for key, passed in significant.items()
    ]
    reverse = {
        "predictor": "ipca_12m",
        "direction": "delinquency_to_predictor",
        "significant": True,
    }
    return pd.DataFrame([*rows, reverse])


def test_precedence_separates_indicators_that_add_information() -> None:
    text = describe_precedence(
        _precedence(household_debt=True, debt_service_ratio=True, selic_rate=False, ipca_12m=False)
    )

    informative, others = text.split(". ", 1)
    assert "endividamento e comprometimento de renda" in informative
    assert "Selic e IPCA em 12 meses" in others


def test_precedence_without_informative_indicators() -> None:
    assert "Nenhum indicador" in describe_precedence(_precedence(household_debt=False))
