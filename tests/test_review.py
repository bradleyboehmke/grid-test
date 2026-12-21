"""Level 2's review queue: operator target days whose model forecast differs from the operator forecast."""

from datetime import date, datetime, timezone

import pandas as pd
import pytest

from grid_forecast import batch, review

DAY = date(2026, 11, 30)
HOURS = pd.date_range("2026-11-30 07:00", periods=24, freq="h", tz="UTC")


def _log(model: dict[str, float], day: date = DAY) -> pd.DataFrame:
    """A prediction log with one unscored target day: a flat model forecast per operator."""
    frames = []
    for operator, mw in model.items():
        frames.append(pd.DataFrame({
            "operator": operator, "target_day": day, "hour": range(1, 25), "time_utc": HOURS,
            "issued_on": date(2026, 11, 29), "model_version": "3", "model_forecast": mw, "served_forecast": mw,
            "naive_forecast": mw, "actual": float("nan"), "operator_forecast": float("nan"), "scored_on": None}))
    return pd.concat(frames, ignore_index=True)[batch.LOG_COLUMNS]


def _demand(operator_forecast: dict[str, float]) -> pd.DataFrame:
    """Demand rows for the target day: not yet reported, but with the operator forecast posted."""
    frames = [pd.DataFrame({"operator": op, "target_day": DAY, "hour": range(1, 25), "time_utc": HOURS,
                            "demand": float("nan"), "operator_forecast": mw})
              for op, mw in operator_forecast.items()]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def state(tmp_path):
    batch.write_log(_log({"ERCOT": 50000.0, "PSCO": 6000.0, "SRP": 4000.0}), tmp_path)
    return tmp_path


DEMAND = _demand({"ERCOT": 51000.0, "PSCO": 4500.0, "SRP": 4000.0})  # 2%, 25% and 0% from the model


def test_the_difference_is_the_days_mean_absolute_gap_as_a_share_of_the_model_forecast(state):
    d = review.differences(batch.read_log(state), DEMAND).set_index("operator")
    assert d.loc["ERCOT", "difference"] == pytest.approx(2.0)
    assert d.loc["PSCO", "difference"] == pytest.approx(25.0)
    assert d.loc["SRP", "difference"] == pytest.approx(0.0)
    assert d.loc["PSCO", "hours"] == 24 and d.loc["PSCO", "hours_compared"] == 24


def test_an_operator_forecast_of_zero_is_a_full_difference_not_a_division_by_zero(state):
    d = review.differences(batch.read_log(state), _demand({"PSCO": 0.0})).set_index("operator")
    assert d.loc["PSCO", "difference"] == pytest.approx(100.0)


def test_hours_without_an_operator_forecast_are_left_out_and_a_day_without_any_has_no_difference(state):
    demand = DEMAND.copy()
    demand.loc[(demand["operator"] == "PSCO") & (demand["hour"] <= 4), "operator_forecast"] = float("nan")
    demand = demand.loc[demand["operator"] != "SRP"]
    d = review.differences(batch.read_log(state), demand).set_index("operator")
    assert d.loc["PSCO", "hours_compared"] == 20 and d.loc["PSCO", "difference"] == pytest.approx(25.0)
    assert d.loc["SRP", "hours_compared"] == 0 and pd.isna(d.loc["SRP", "difference"])


def test_the_queue_holds_the_operator_days_past_the_threshold(state):
    q = review.queue(batch.read_log(state), DEMAND, review.read_reviews(state), threshold=15)
    assert q[["operator", "target_day"]].values.tolist() == [["PSCO", DAY]]


def test_the_threshold_comes_from_config():
    assert 0 < review.settings()["threshold"] < 100


def test_scored_target_days_are_not_reviewable(state):
    log = batch.read_log(state)
    log["actual"] = 5000.0
    assert review.differences(log, DEMAND).empty


def test_accept_is_logged_and_leaves_the_served_forecast_alone(state):
    now = datetime(2026, 11, 29, 19, 0, tzinfo=timezone.utc)
    review.decide(state, DEMAND, "PSCO", DAY, "accept", reviewer="Brad", now=now)
    reviews = review.read_reviews(state)
    assert reviews.to_dict("records") == [{"operator": "PSCO", "target_day": DAY, "decision": "accept",
                                           "difference": pytest.approx(25.0), "reviewer": "Brad",
                                           "decided_at": pd.Timestamp(now)}]
    log = batch.read_log(state)
    assert log["served_forecast"].equals(log["model_forecast"])
    assert review.queue(log, DEMAND, reviews, threshold=15).empty


def test_override_serves_the_operator_forecast_for_that_operator_day_and_keeps_the_model_forecast(state):
    before = batch.read_log(state)
    review.decide(state, DEMAND, "PSCO", DAY, "override")
    after = batch.read_log(state)
    psco = after["operator"] == "PSCO"
    assert (after.loc[psco, "served_forecast"] == 4500.0).all()
    assert after["model_forecast"].equals(before["model_forecast"])
    assert after.loc[~psco, "served_forecast"].equals(before.loc[~psco, "served_forecast"])
    assert review.read_reviews(state)["decision"].tolist() == ["override"]


def test_override_keeps_the_model_forecast_for_hours_without_an_operator_forecast(state):
    demand = DEMAND.copy()
    demand.loc[(demand["operator"] == "PSCO") & (demand["hour"] == 1), "operator_forecast"] = float("nan")
    review.decide(state, demand, "PSCO", DAY, "override")
    psco = batch.read_log(state).query("operator == 'PSCO'").set_index("hour")["served_forecast"]
    assert psco[1] == 6000.0 and (psco.drop(1) == 4500.0).all()


def test_an_operator_day_is_reviewed_once(state):
    review.decide(state, DEMAND, "PSCO", DAY, "accept")
    with pytest.raises(ValueError, match="already"):
        review.decide(state, DEMAND, "PSCO", DAY, "override")


def test_a_review_needs_a_known_decision_and_an_open_operator_day(state):
    with pytest.raises(ValueError, match="accept or override"):
        review.decide(state, DEMAND, "PSCO", DAY, "adjust")
    with pytest.raises(ValueError, match="not in the prediction log"):
        review.decide(state, DEMAND, "PJM", DAY, "accept")
    log = batch.read_log(state)
    log["actual"] = 5000.0
    batch.write_log(log, state)
    with pytest.raises(ValueError, match="scored"):
        review.decide(state, DEMAND, "PSCO", DAY, "accept")


def test_override_needs_an_operator_forecast(state):
    with pytest.raises(ValueError, match="no operator forecast"):
        review.decide(state, DEMAND.loc[DEMAND["operator"] != "PSCO"], "PSCO", DAY, "override")


def test_hourly_shows_one_operator_days_forecasts_side_by_side(state):
    hours = review.hourly(batch.read_log(state), DEMAND, "PSCO", DAY)
    assert list(hours.columns) == ["hour", "time_utc", "model forecast", "served forecast", "naive forecast",
                                   "operator forecast"]
    assert len(hours) == 24 and (hours["operator forecast"] == 4500.0).all()


def test_outcomes_compare_the_model_and_served_forecasts_on_reviewed_days_once_scored(state):
    review.decide(state, DEMAND, "PSCO", DAY, "override")
    review.decide(state, DEMAND, "ERCOT", DAY, "accept")
    log = batch.read_log(state)
    assert review.outcomes(log, review.read_reviews(state)).empty  # nothing scored yet
    log["actual"] = log["operator"].map({"ERCOT": 50000.0, "PSCO": 5000.0, "SRP": 4000.0})
    out = review.outcomes(log, review.read_reviews(state))
    assert out.index.tolist() == ["accept", "override"]
    assert out.loc["override", "days"] == 1
    assert out.loc["override", "model forecast"] == pytest.approx(20.0)   # 6000 against 5000
    assert out.loc["override", "served forecast"] == pytest.approx(10.0)  # 4500 against 5000
    assert out.loc["accept", "model forecast"] == out.loc["accept", "served forecast"] == pytest.approx(0.0)
