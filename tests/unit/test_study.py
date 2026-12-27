import numpy as np
import pandas as pd
import pytest

from credit_monitor.analysis.study import PREDICTORS, TARGET, Study, run_study


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    index = pd.date_range("2005-01-01", "2026-10-01", freq="MS")
    columns = [TARGET, "household_delinquency_free_credit", *PREDICTORS]
    changes = pd.DataFrame(rng.normal(size=(len(index), len(columns))), index, columns)
    lagged_debt = changes["household_debt"].shift(1).fillna(0)
    for target in columns[:2]:
        changes[target] += lagged_debt
    return changes.cumsum()


@pytest.fixture(scope="module")
def study() -> Study:
    return run_study(_panel())


def test_finds_the_planted_relationship_in_every_scenario(study: Study) -> None:
    significant = study.lags[study.lags["q_value"] < 0.05]
    debt = significant[significant["predictor"] == "household_debt"]

    assert set(debt.loc[debt["lag"] == 1, "scenario"]) == {
        "main",
        "free_credit",
        "without_pandemic",
        "free_credit_without_pandemic",
        "through_latest",
    }


def test_main_result_ignores_everything_after_the_accounting_change(study: Study) -> None:
    panel = _panel()
    panel.loc["2025-01-01":] += 50

    changed = run_study(panel)

    def main(table: pd.DataFrame) -> pd.DataFrame:
        return table[table["scenario"] == "main"]

    pd.testing.assert_frame_equal(main(study.lags), main(changed.lags))
    pd.testing.assert_frame_equal(main(study.precedence), main(changed.precedence))
    assert not study.lags.equals(changed.lags)


def test_precedence_is_tested_in_both_directions(study: Study) -> None:
    main = study.precedence[study.precedence["scenario"] == "main"]
    debt = main[main["predictor"] == "household_debt"].set_index("direction")["adjusted_p_value"]

    assert debt["predictor_to_delinquency"] < 0.05
    assert debt["delinquency_to_predictor"] > 0.05


def test_stationarity_covers_levels_and_changes_of_every_series(study: Study) -> None:
    assert len(study.stationarity) == 2 * (2 + len(PREDICTORS))
    changes = study.stationarity[study.stationarity["form"] == "change"]
    assert (changes["verdict"] == "estacionária").all()
