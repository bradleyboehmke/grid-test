"""Build the committed snapshot in data/snapshot/, re-cut between terms.

    python -m grid_forecast.snapshot [--eia-cache DIR] [--weather-cache DIR] [--only demand|weather]

Demand covers DEMAND_START..END by EIA's Data Date. Weather is hourly in UTC and runs
WEATHER_START..WEATHER_END: a day past END, so it covers END's last local hours in every
operator's time zone. It starts later than demand because Open-Meteo's archive of
48-hour-old forecasts is patchy before February 2024 (docs/adr/0001); demand starts
earlier so lags exist from the first training row.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from grid_forecast import config, eia930, open_meteo

DEMAND_START = date(2023, 12, 1)
WEATHER_START = date(2024, 2, 1)
END = date(2026, 11, 30)
WEATHER_END = END + timedelta(days=1)

SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "data" / "snapshot"
DEMAND_FILE = "eia930_demand.parquet"
WEATHER_FILES = {open_meteo.FORECAST: "weather_forecast.parquet", open_meteo.OBSERVED: "weather_observed.parquet"}


def demand(start: date, end: date, cache_dir: Path | None = None) -> pd.DataFrame:
    """Raw EIA-930 rows for every operator whose Data Date is in start..end."""
    codes = [o.eia_code for o in config.operators()]
    frames = [eia930.fetch(name, codes, cache_dir) for name in eia930.six_month_files(start, end)]
    return eia930.within(pd.concat(frames, ignore_index=True), start, end)


def weather(kind: str, start: date, end: date, cache_dir: Path | None = None) -> pd.DataFrame:
    """Hourly weather for every operator's weather point, UTC dates start..end.

    With cache_dir, each operator's download is kept there, so a run stopped by
    Open-Meteo's daily limit resumes where it stopped.
    """
    frames = []
    for o in config.operators():
        p = o.weather_point
        cached = cache_dir / f"{kind}_{o.name}_{p.latitude}_{p.longitude}_{start}_{end}.parquet" if cache_dir else None
        if cached is not None and cached.exists():
            frames.append(pd.read_parquet(cached))
            continue
        df = open_meteo.fetch(kind, o.name, p, start, end)
        if cached is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cached, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eia-cache", type=Path, help="folder holding already-downloaded EIA-930 files")
    parser.add_argument("--weather-cache", type=Path, help="folder to keep each operator's weather download in")
    parser.add_argument("--only", choices=["demand", "weather"])
    args = parser.parse_args()
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "demand"):
        demand(DEMAND_START, END, args.eia_cache).to_parquet(SNAPSHOT_DIR / DEMAND_FILE, index=False)
    if args.only in (None, "weather"):
        for kind, name in WEATHER_FILES.items():
            weather(kind, WEATHER_START, WEATHER_END, args.weather_cache).to_parquet(SNAPSHOT_DIR / name, index=False)


if __name__ == "__main__":
    main()
