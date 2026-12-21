"""The level-0 model: one LightGBM model across all operators, with fixed settings.

Settings live in config/model.yaml. The model predicts demand in MW for each target hour
from features.FEATURES. At level 0 a person saves it to a file; at level 1 the registry
keeps it, and the daily batch job forecasts with the champion.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from grid_forecast import config, features, open_meteo

MODEL_FILE = config.CONFIG_DIR.parent / "models" / "level0_lightgbm.txt"  # where a person saves it at level 0


def settings(path: Path = config.CONFIG_DIR / "model.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def split(rows: pd.DataFrame, holdout_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, holdout): the holdout is the last holdout_days target days in rows."""
    first_held = max(rows["target_day"]) - timedelta(days=holdout_days - 1)
    held = rows["target_day"] >= first_held
    return rows.loc[~held], rows.loc[held]


def train(rows: pd.DataFrame, model_settings: dict) -> lgb.Booster:
    """Fit on rows with usable demand (present and above zero): features.FEATURES -> demand."""
    usable = rows.loc[rows["demand"] > 0]
    data = lgb.Dataset(usable[features.FEATURES], label=usable["demand"])
    return lgb.train(model_settings["params"], data, num_boost_round=model_settings["num_boost_round"])


def predict(booster: lgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    return booster.predict(rows[features.FEATURES])


def save(booster: lgb.Booster, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(path)


def load(path: Path) -> lgb.Booster:
    return lgb.Booster(model_file=path)


def forecast(booster: lgb.Booster, day: date, demand: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """The model forecast for every target hour of one target day, with the naive forecast beside it.

    Raises ValueError if the weather forecast or recent demand the features need is missing,
    rather than forecasting from gaps.
    """
    rows = features.build(features.target_hours(day), demand, weather)
    no_weather = sorted(set(rows.loc[rows[open_meteo.VARIABLES].isna().any(axis=1), "operator"]))
    if no_weather:
        raise ValueError(f"No weather forecast for {', '.join(no_weather)} on {day}. "
                         "Run `python -m grid_forecast.refresh` first.")
    no_demand = sorted(set(rows.loc[rows["mean_demand_week_to_48h_before"].isna(), "operator"]))
    if no_demand:
        raise ValueError(f"No demand from the week before 48 hours ahead of {day} for {', '.join(no_demand)}. "
                         "Run `python -m grid_forecast.refresh` first.")
    out = rows[features.KEYS].copy()
    out["operator"] = out["operator"].astype(str)
    out["model_forecast"] = predict(booster, rows)
    out["naive_forecast"] = rows[features.NAIVE].to_numpy()
    return out
