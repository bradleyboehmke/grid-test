"""The promotion gate: beat the champion on gated operators, and make none much worse."""

import pandas as pd

from grid_forecast import evaluate

GATED = ["ERCOT", "PSCO"]
CHAMPION = pd.Series({"ERCOT": 3.0, "PSCO": 6.0, "SRP": 30.0})


def test_settings_come_from_config():
    assert evaluate.gate_settings()["max_worse_relative"] == 0.10


def test_the_first_candidate_passes():
    assert evaluate.gate(pd.Series({"ERCOT": 9.0}), None, GATED, 0.10).passed


def test_a_better_candidate_passes():
    d = evaluate.gate(pd.Series({"ERCOT": 2.9, "PSCO": 5.5, "SRP": 40.0}), CHAMPION, GATED, 0.10)
    assert d.passed and d.checks["within limit"].all()


def test_a_tie_fails():
    assert not evaluate.gate(CHAMPION, CHAMPION, GATED, 0.10).passed


def test_one_operator_much_worse_fails_even_if_the_mean_improves():
    # ERCOT 3.0 -> 3.4 is 13% worse, past the 10% limit; PSCO's gain makes the mean better.
    d = evaluate.gate(pd.Series({"ERCOT": 3.4, "PSCO": 4.0, "SRP": 30.0}), CHAMPION, GATED, 0.10)
    assert not d.passed and "ERCOT" in d.reason
    assert d.checks.loc["ERCOT", "limit"] == 3.0 * 1.1


def test_ungated_operators_dont_count():
    d = evaluate.gate(pd.Series({"ERCOT": 2.9, "PSCO": 5.9, "SRP": 90.0}), CHAMPION, GATED, 0.10)
    assert d.passed and "SRP" not in d.checks.index
