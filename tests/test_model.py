"""Train, save, load and predict with the level-0 model."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from grid_forecast import features, model


def table(days=60, seed=0):
    rng = np.random.default_rng(seed)
    targets = pd.concat([features.target_hours(date(2025, 1, 1) + timedelta(days=d)) for d in range(days)], ignore_index=True)
    out = targets.copy()
    for f in features.FEATURES:
        if f not in out:
            out[f] = rng.normal(size=len(out))
    out["operator"] = pd.Categorical(out["operator"], categories=["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"])
    out["demand"] = 1000 + 100 * out["temperature_2m"] + out["operator"].cat.codes.astype(int) * 500
    return out


SMALL = {"params": {"objective": "regression", "num_leaves": 7, "learning_rate": 0.1, "num_threads": 1,
                    "seed": 1, "deterministic": True, "verbose": -1}, "num_boost_round": 30, "holdout_days": 7}


def test_settings_come_from_config():
    s = model.settings()
    assert s["num_boost_round"] > 0 and s["holdout_days"] == 42 and s["params"]["seed"] == 7075


def test_split_holds_out_the_last_days():
    t = table(days=20)
    train, holdout = model.split(t, holdout_days=7)
    assert holdout.target_day.min() == date(2025, 1, 14) and holdout.target_day.max() == date(2025, 1, 20)
    assert train.target_day.max() == date(2025, 1, 13)
    assert len(train) + len(holdout) == len(t)


def test_training_skips_rows_without_usable_demand():
    t = table()
    t.loc[:99, "demand"] = np.nan
    t.loc[100:199, "demand"] = 0.0
    booster = model.train(t, SMALL)
    assert booster.num_trees() == 30
    assert set(booster.feature_name()) == set(features.FEATURES)


def test_a_saved_model_predicts_what_the_trained_one_did(tmp_path):
    t = table()
    booster = model.train(t, SMALL)
    path = tmp_path / "model.txt"
    model.save(booster, path)
    np.testing.assert_allclose(model.predict(model.load(path), t), model.predict(booster, t))


def test_the_model_learns_the_signal():
    t = table()
    train, holdout = model.split(t, 7)
    pred = model.predict(model.train(train, SMALL), holdout)
    assert np.mean(np.abs(pred - holdout.demand) / holdout.demand) < 0.1


OPERATORS = ["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"]


def every_operator(start, end, **columns):
    times = pd.date_range(start, end, freq="h", tz="UTC")
    return pd.concat([pd.DataFrame({"operator": o, "time_utc": times, **columns}) for o in OPERATORS], ignore_index=True)


WEATHER = {"temperature_2m": 30.0, "relative_humidity_2m": 50.0, "cloud_cover": 10.0}


def test_the_saved_model_file_takes_todays_features():
    assert model.load(model.MODEL_FILE).feature_name() == features.FEATURES


def test_forecast_gives_every_target_hour_of_the_day():
    hist = every_operator("2024-12-01", "2025-01-31", demand=1000.0)
    weather = every_operator("2024-12-01", "2025-01-31", **WEATHER)
    out = model.forecast(model.train(table(), SMALL), date(2025, 1, 20), hist, weather)
    assert list(out.columns) == ["operator", "target_day", "hour", "time_utc", "model_forecast", "naive_forecast"]
    assert out.naive_forecast.eq(1000.0).all()
    assert out.groupby("operator").size().to_dict() == {o: 24 for o in OPERATORS}
    assert out.model_forecast.notna().all()


def test_forecast_refuses_a_day_with_no_weather_forecast():
    hist = every_operator("2024-12-01", "2025-01-31", demand=1000.0)
    weather = every_operator("2024-12-01", "2025-01-10", **WEATHER)
    with pytest.raises(ValueError, match="weather forecast"):
        model.forecast(model.train(table(), SMALL), date(2025, 1, 20), hist, weather)


def test_forecast_refuses_a_day_with_no_recent_demand():
    hist = every_operator("2024-12-01", "2025-01-10", demand=1000.0)
    weather = every_operator("2025-01-19", "2025-01-22", **WEATHER)
    with pytest.raises(ValueError, match="demand"):
        model.forecast(model.train(table(), SMALL), date(2025, 1, 20), hist, weather)
