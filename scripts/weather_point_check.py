"""How well does each weather point's temperature explain its operator's demand?

    uv run python scripts/weather_point_check.py [--try OPERATOR=City:lat,lon ...]

For each operator, a linear fit of daily mean demand on heating and cooling degree-days
(base 65 °F) from the point's observed daily mean temperature, plus a weekday/weekend
term, over the snapshot's weather window. Prints R² as a Markdown table. A point is
clearly weak when its R² is far below the others'; --try fetches an alternative city.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from grid_forecast import config, eia930, open_meteo, snapshot
from grid_forecast.config import WeatherPoint


def daily_demand(demand: pd.DataFrame, code: str) -> pd.Series:
    d = demand[(demand["Balancing Authority"] == code) & (demand["Demand (MW)"] > 0)]
    return d.groupby(eia930.data_dates(d))["Demand (MW)"].mean()


def daily_temperature(weather: pd.DataFrame, timezone: str) -> pd.Series:
    local = weather["time_utc"].dt.tz_convert(timezone).dt.date
    return weather.groupby(local)["temperature_2m"].mean()


def r_squared(demand: pd.Series, temperature: pd.Series) -> float:
    df = pd.concat({"y": demand, "t": temperature}, axis=1).dropna()
    df = df[(df.index >= snapshot.WEATHER_START) & (df.index <= snapshot.END)]  # whole local days only
    weekend = pd.to_datetime(df.index).dayofweek >= 5
    X = np.column_stack([np.ones(len(df)), np.maximum(65 - df["t"], 0), np.maximum(df["t"] - 65, 0), weekend])
    y = df["y"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X.astype(float), y, rcond=None)
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--try", dest="alternatives", nargs="*", default=[], metavar="OP=City:lat,lon")
    args = parser.parse_args()
    demand = pd.read_parquet(snapshot.SNAPSHOT_DIR / snapshot.DEMAND_FILE)
    observed = pd.read_parquet(snapshot.SNAPSHOT_DIR / snapshot.WEATHER_FILES[open_meteo.OBSERVED])
    ops = {o.name: o for o in config.operators()}
    print("| Operator | Weather point | R² |\n|---|---|---|")
    for o in ops.values():
        r2 = r_squared(daily_demand(demand, o.eia_code), daily_temperature(observed[observed["operator"] == o.name], o.timezone))
        print(f"| {o.name} | {o.weather_point.city} | {r2:.2f} |")
    for alt in args.alternatives:
        name, rest = alt.split("=")
        city, coords = rest.split(":")
        lat, lon = map(float, coords.split(","))
        o = ops[name]
        w = open_meteo.fetch(open_meteo.OBSERVED, name, WeatherPoint(city, lat, lon), snapshot.WEATHER_START, snapshot.WEATHER_END)
        r2 = r_squared(daily_demand(demand, o.eia_code), daily_temperature(w, o.timezone))
        print(f"| {name} | {city} (alternative) | {r2:.2f} |")


if __name__ == "__main__":
    main()
