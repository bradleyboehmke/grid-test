"""Load demand and weather forecasts as tidy tables: the snapshot, plus any refresh.

EIA-930 rows become one row per operator and target hour, keyed by the UTC time at the
end of the hour, which is unique even on the day daylight saving time ends (when local
hours repeat). Nothing is removed: missing, zero and negative demand stay in, for
whatever uses the table to decide about.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from grid_forecast import config, eia930, open_meteo, refresh, snapshot

HOURLY_COLUMNS = ["operator", "target_day", "hour", "time_utc", "demand", "operator_forecast"]


def hourly(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw EIA-930 rows as one row per operator and target hour, ordered by operator and time."""
    names = {o.eia_code: o.name for o in config.operators()}
    out = pd.DataFrame({
        "operator": raw["Balancing Authority"].map(names).astype(str),
        "target_day": eia930.data_dates(raw),
        "hour": raw["Hour Number"].astype(int),
        "time_utc": pd.to_datetime(raw["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p").dt.tz_localize("UTC"),
        "demand": raw["Demand (MW)"].astype(float),
        "operator_forecast": raw["Demand Forecast (MW)"].astype(float),
    })
    return out.sort_values(["operator", "time_utc"]).reset_index(drop=True)


def _read(name: str, folders: list[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(f / name) for f in folders if (f / name).exists()]
    return pd.concat(frames, ignore_index=True)


def load(live: bool = False, snapshot_dir: Path = snapshot.SNAPSHOT_DIR,
         live_dir: Path = refresh.LIVE_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly demand, weather forecasts) from the snapshot, plus data/live if live=True.

    Training and scoring use the snapshot alone, so lessons reproduce whether or not
    someone has run the refresh. Serving adds the refresh, which holds only what came
    after the snapshot, so the two never overlap.
    """
    folders = [snapshot_dir, live_dir] if live else [snapshot_dir]
    demand = hourly(_read(snapshot.DEMAND_FILE, folders))
    weather = _read(snapshot.WEATHER_FILES[open_meteo.FORECAST], folders)
    weather = weather.astype({v: float for v in open_meteo.VARIABLES})
    return demand, weather.sort_values(["operator", "time_utc"]).reset_index(drop=True)
