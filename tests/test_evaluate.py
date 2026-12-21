"""MAPE by operator, every forecast scored on the same hours."""

import numpy as np
import pandas as pd
import pytest

from grid_forecast import evaluate


def test_mape_by_operator_scores_each_forecast():
    df = pd.DataFrame({"operator": ["A", "A", "B"], "demand": [100.0, 200.0, 50.0],
                       "model": [110.0, 180.0, 50.0], "naive": [100.0, 100.0, 25.0]})
    out = evaluate.mape_by_operator(df, ["model", "naive"])
    assert out.loc["A", "model"] == pytest.approx(10.0)
    assert out.loc["A", "naive"] == pytest.approx(25.0)
    assert out.loc["B", "naive"] == pytest.approx(50.0)
    assert out.loc["A", "hours"] == 2


def test_hours_without_actuals_or_any_forecast_are_left_out_for_every_forecast():
    df = pd.DataFrame({"operator": ["A"] * 4, "demand": [100.0, 0.0, np.nan, 100.0],
                       "model": [110.0, 1.0, 1.0, 120.0], "naive": [100.0, 1.0, 1.0, np.nan]})
    out = evaluate.mape_by_operator(df, ["model", "naive"])
    assert out.loc["A", "hours"] == 1
    assert out.loc["A", "model"] == pytest.approx(10.0)


def test_operators_keep_the_order_given():
    df = pd.DataFrame({"operator": pd.Categorical(["B", "A"], categories=["B", "A"]), "demand": [1.0, 1.0], "m": [1.0, 1.0]})
    assert list(evaluate.mape_by_operator(df, ["m"]).index) == ["B", "A"]
