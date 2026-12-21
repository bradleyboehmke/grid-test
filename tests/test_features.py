"""Features for each target hour use only what was available at the issue time."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from grid_forecast import data, features

H = pd.Timedelta(hours=1)


def history(operator="PJM", start="2025-01-01T00:00", hours=24 * 30, demand=None):
    times = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    values = np.arange(hours, dtype=float) + 1000 if demand is None else demand
    return pd.DataFrame({"operator": operator, "time_utc": times, "demand": values})


def weather_for(hist):
    w = hist[["operator", "time_utc"]].copy()
    w["temperature_2m"] = np.linspace(20, 80, len(w))
    w["relative_humidity_2m"] = 50.0
    w["cloud_cover"] = 25.0
    return w


def test_target_hours_follow_local_time():
    t = features.target_hours(date(2025, 1, 15))
    pjm = t[t.operator == "PJM"]
    assert list(pjm.hour) == list(range(1, 25))
    assert pjm.time_utc.iloc[0] == pd.Timestamp("2025-01-15T06:00", tz="UTC")  # 01:00 EST
    assert pjm.time_utc.iloc[-1] == pd.Timestamp("2025-01-16T05:00", tz="UTC")  # 24:00 EST
    assert set(t.operator) == {"ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"}


def test_target_hours_has_23_and_25_hours_on_dst_days_except_in_phoenix():
    spring, fall = features.target_hours(date(2025, 3, 9)), features.target_hours(date(2025, 11, 2))
    assert spring.groupby("operator").size().to_dict() == {
        "CAISO": 23, "ERCOT": 23, "NEVP": 23, "PJM": 23, "PSCO": 23, "SRP": 24}
    assert fall.groupby("operator").size()["PJM"] == 25


def test_target_hours_match_the_snapshots_eia_rows():
    hourly = data.load()[0]
    day = date(2024, 11, 3)  # daylight saving time ends: 25 hours
    expected = hourly[hourly.target_day == day][["operator", "target_day", "hour", "time_utc"]]
    got = features.target_hours(day)
    key = ["operator", "hour"]
    pd.testing.assert_frame_equal(
        got.sort_values(key).reset_index(drop=True), expected.sort_values(key).reset_index(drop=True),
        check_dtype=False)


def build_one(hist, target_time):
    targets = pd.DataFrame({"operator": ["PJM"], "target_day": [target_time.date()], "hour": [12],
                            "time_utc": [target_time]})
    return features.build(targets, hist, weather_for(hist)).iloc[0]


def test_lags_are_demand_48_and_72_hours_and_one_week_before():
    hist = history()
    t = hist.time_utc.iloc[400]
    row = build_one(hist, t)
    assert row.demand_48h_before == hist.demand.iloc[400 - 48]
    assert row.demand_72h_before == hist.demand.iloc[400 - 72]
    assert row.demand_same_hour_last_week == hist.demand.iloc[400 - 168]
    assert row.mean_demand_week_to_48h_before == hist.demand.iloc[400 - 48 - 167: 400 - 48 + 1].mean()


def test_same_hour_last_week_is_the_same_local_hour_across_a_clock_change():
    hist = history(start="2025-03-01T00:00")
    noon_edt = pd.Timestamp("2025-03-12T16:00", tz="UTC")  # 12:00 EDT, three days after clocks went forward
    row = build_one(hist, noon_edt)
    assert row.demand_same_hour_last_week == hist.set_index("time_utc").demand[pd.Timestamp("2025-03-05T17:00", tz="UTC")]  # 12:00 EST


def test_one_bad_hour_doesnt_blank_the_weeks_mean():
    hist = history()
    t = hist.time_utc.iloc[400]
    hist.loc[hist.time_utc == t - 48 * H, "demand"] = 0.0
    window = hist.demand.iloc[400 - 48 - 167: 400 - 48]
    assert build_one(hist, t).mean_demand_week_to_48h_before == window.mean()


def test_nothing_after_48_hours_before_the_target_hour_changes_the_features():
    hist = history()
    t = hist.time_utc.iloc[400]
    before = build_one(hist, t)
    changed = hist.copy()
    changed.loc[changed.time_utc > t - 48 * H, "demand"] = -1.0
    pd.testing.assert_series_equal(before, build_one(changed, t))


def test_nonpositive_or_missing_demand_is_not_used_as_a_lag():
    hist = history()
    t = hist.time_utc.iloc[400]
    hist.loc[hist.time_utc == t - 48 * H, "demand"] = 0.0
    hist.loc[hist.time_utc == t - 168 * H, "demand"] = np.nan
    row = build_one(hist, t)
    assert np.isnan(row.demand_48h_before) and np.isnan(row.demand_same_hour_last_week)


def test_weather_is_the_forecast_for_the_target_hour_and_its_day():
    hist = history()
    targets = features.target_hours(date(2025, 1, 20))
    targets = targets[targets.operator == "PJM"]
    out = features.build(targets, hist, weather_for(hist))
    wx = weather_for(hist).set_index("time_utc")
    assert (out.temperature_2m.to_numpy() == wx.loc[targets.time_utc, "temperature_2m"].to_numpy()).all()
    assert (out.day_max_temperature == out.temperature_2m.max()).all()
    assert (out.day_min_temperature == out.temperature_2m.min()).all()


def test_calendar_features():
    hist = history(hours=24 * 400)
    targets = features.target_hours(date(2025, 7, 4))  # a Friday and a federal holiday
    out = features.build(targets[targets.operator == "PJM"], hist, weather_for(hist))
    assert (out.day_of_week == 4).all() and (out.holiday == 1).all() and (out.day_of_year == 185).all()
    assert list(out.columns[: len(features.KEYS)]) == features.KEYS
    assert out.operator.dtype == "category"
    assert list(out.operator.cat.categories) == ["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"]


def test_build_returns_every_feature_and_the_keys_in_order():
    hist = history()
    targets = features.target_hours(date(2025, 1, 20))
    out = features.build(targets[targets.operator == "PJM"], hist, weather_for(hist))
    assert list(out.columns) == features.KEYS + [c for c in features.FEATURES if c not in features.KEYS]


def test_table_adds_actuals_and_the_operator_forecast_from_the_first_weather_day():
    hourly, weather = data.load()
    t = features.table(hourly, weather)
    assert t.target_day.min() == date(2024, 2, 1)
    assert list(t.columns[-2:]) == ["demand", "operator_forecast"]
    assert len(t) == (hourly.target_day >= date(2024, 2, 1)).sum()
    assert t.temperature_2m.notna().all()
