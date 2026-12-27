# Monitor de crédito no Brasil

**Quando o endividamento das famílias vira inadimplência?**

**[Abrir o dashboard](https://monitor-credito-brasil.streamlit.app)** (se estiver hibernando, clique no botão para reativá-lo)

Quem concede crédito quer perceber o risco antes que ele vire atraso. Este projeto coleta dados públicos do Banco Central e do IBGE, mede com quantos meses de antecedência juros, dívida, renda comprometida, inflação e desemprego se movem em relação à inadimplência das famílias e testa se isso ajuda a prevê-la.

## Principal achado

<!-- gerado:achados -->
- Variações do endividamento antecipam variações da inadimplência na mesma direção, com **1 mês de antecedência** (correlação de 0,29). Sem os meses de pandemia, essa correlação deixa de ser significativa.
- Pelo teste de Granger, o passado de **endividamento e comprometimento de renda** acrescenta informação ao da própria inadimplência. Não há evidência disso para Selic, IPCA em 12 meses e desocupação.
- **Nenhum modelo supera**, com significância estatística, a regra de repetir o último valor publicado.
<!-- /gerado:achados -->

![Correlação de cada indicador com a inadimplência, de 0 a 24 meses de antecedência](reports/figures/lags.png)

Uma antecedência de 1 mês tem pouco uso prático: o Banco Central divulga o endividamento de um mês junto com a inadimplência do mês seguinte. Associação também não prova causa.

As conclusões usam dados até dezembro de 2024, porque uma mudança contábil elevou a inadimplência medida a partir de 2025 ([detalhes](#limitações)).

## Como rodar

Com Docker instalado, na pasta do projeto:

```bash
cp .env.example .env && docker compose up --build --wait
```

- Dashboard: http://localhost:8501
- API e documentação: http://localhost:8000

Os dados já vêm no repositório, então nada depende das fontes estarem no ar.

## Arquitetura

```mermaid
flowchart LR
    BC[Banco Central<br>SGS] --> coleta
    IBGE[IBGE<br>SIDRA] --> coleta
    coleta[Coleta] --> banco[(PostgreSQL)]
    banco --> analise[Análise]
    banco --> modelos[Modelos]
    analise --> resultados[Tabelas e gráficos]
    modelos --> resultados
    banco --> api[API]
    resultados --> api
    api --> dashboard[Dashboard]
```

| Camada | Pasta em `src/credit_monitor` | Responsabilidade |
| --- | --- | --- |
| Domínio | `domain` | Séries, prazos de divulgação e regras, sem dependência de framework |
| Coleta | `collection` | Leitura das duas fontes, com timeout e novas tentativas |
| Armazenamento | `storage` | Gravação idempotente, com histórico de revisões |
| Análise | `analysis` | Estacionariedade, defasagens e precedência |
| Modelos | `models` | Previsão e avaliação mês a mês |
| API | `api` | Leitura de dados e resultados, com FastAPI |
| Dashboard | `dashboard` | Interface em Streamlit, que só conversa com a API |

- **Os modelos não são treinados a cada requisição.** A avaliação roda uma vez por mês, e a API só lê o resultado.
- **Os dados são versionados.** No dia 21 de cada mês, o GitHub Actions coleta, refaz a análise, roda os testes e só então grava o resultado no repositório, inclusive os números deste README.
- **A versão hospedada não usa banco.** No Streamlit Community Cloud, a mesma API roda junto do dashboard e lê os dados versionados. Cada atualização mensal chega ao site pelo próprio repositório.

## Metodologia

1. **Estacionariedade antes de correlação.** As séries passam pelos testes ADF e KPSS. As correlações usam variações mensais sem sazonalidade, porque séries com tendência se correlacionam mesmo sem ter relação.
2. **Defasagens de 0 a 24 meses.** A inércia de cada série é removida antes da correlação, e a significância é corrigida pelo número de testes. A análise é repetida sem a pandemia, só com crédito livre e com os dados de 2025 em diante.
3. **Avaliação sem informação futura.** Cada previsão é refeita como se fosse feita na época, só com o que já estava publicado, inclusive nos atrasos do Banco Central em 2022. Os modelos são retreinados a cada mês.
4. **Baseline obrigatório.** SARIMA e Ridge, com e sem os indicadores, competem com a regra de repetir o último valor publicado. A diferença passa pelo teste de Diebold-Mariano, com correção para múltiplas comparações.

Erro médio absoluto, em pontos percentuais, por distância do último dado publicado (meses previstos: jan/2019 a dez/2024):

<!-- gerado:erros -->
| Modelo | 1 mês | 3 meses | 6 meses | 12 meses |
| --- | ---: | ---: | ---: | ---: |
| **Repete o último valor** (referência) | 0,09 | 0,18 | 0,29 | 0,46 |
| Repete o ano anterior | 0,45 | 0,45 | 0,45 | 0,46 |
| SARIMA, só histórico | 0,07 | 0,19 | 0,33 | 0,53 |
| SARIMA + indicadores | 0,08 | 0,21 | 0,36 | 0,55 |
| Ridge, só histórico | 0,08 | 0,19 | 0,32 | 0,53 |
| Ridge + indicadores | 0,07 | 0,16 | 0,26 | 0,45 |
<!-- /gerado:erros -->

## Limitações

- **Quebra em 2025.** A Resolução CMN 4.966 mudou a contabilidade do crédito. O Banco Central [estima](https://www.bcb.gov.br/content/ri/relatorioinflacao/202509/rpm202509b6p.pdf) que ela explique cerca de 70% da alta da inadimplência até junho de 2025.
- **Valores revisados.** As fontes só oferecem os números atuais, não os divulgados na época. O repositório passou a guardar as revisões a partir de dezembro de 2026.
- **Datas de divulgação.** Foram conferidas nas notas do Banco Central de 2019 em diante. Antes disso, o projeto usa um prazo fixo.
- **Amostra pequena.** São menos de 200 meses de inadimplência. A falta de significância não prova que os indicadores sejam inúteis.
- **Dados agregados.** Os resultados descrevem o país, não o risco de uma pessoa ou de uma carteira.

## Desenvolvimento

Requer [uv](https://docs.astral.sh/uv/) e Docker.

```bash
docker compose up -d --wait database
uv sync
uv run credit-monitor load-snapshot   # carrega os dados versionados
uv run credit-monitor collect         # busca dados novos nas fontes
uv run credit-monitor analyze         # defasagens e precedência
uv run credit-monitor evaluate        # modelos contra os baselines
```

```bash
uv run --env-file .env pytest
uv run ruff check && uv run ruff format --check && uv run mypy
```

**Fontes:** Banco Central, SGS [21084](https://api.bcb.gov.br/dados/serie/bcdata.sgs.21084/dados?formato=json), 21112, 29037, 29034 e 4189. IBGE, SIDRA tabelas [1737](https://sidra.ibge.gov.br/tabela/1737) e [6381](https://sidra.ibge.gov.br/tabela/6381).
