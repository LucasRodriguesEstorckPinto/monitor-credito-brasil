from credit_monitor.analysis.study import TARGET

INDICATORS = {
    TARGET: "Inadimplência, pessoas físicas",
    "household_debt": "Endividamento",
    "debt_service_ratio": "Comprometimento de renda",
    "selic_rate": "Selic",
    "ipca_12m": "IPCA em 12 meses",
    "unemployment_rate": "Desocupação",
}
UNITS = {
    TARGET: "% da carteira",
    "household_debt": "% da renda em 12 meses",
    "debt_service_ratio": "% da renda mensal",
    "selic_rate": "% ao ano",
    "ipca_12m": "%",
    "unemployment_rate": "% da força de trabalho",
}
MODELS = {
    "naive": "Repete o último valor",
    "seasonal_naive": "Repete o ano anterior",
    "sarima_history": "SARIMA, só histórico",
    "sarimax_indicators": "SARIMA + indicadores",
    "ridge_history": "Ridge, só histórico",
    "ridge_indicators": "Ridge + indicadores",
}
