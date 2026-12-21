"""Fetch the data that arrived after the snapshot, with no key.

    python -m grid_forecast.refresh [--out data/live] [--through YYYY-MM-DD]

Writes the snapshot's three files again, holding only what comes after the snapshot:
demand from the day after its END through the day after --through (default: today),
whose rows hold only the operator forecast EIA posts before the issue time, which the
review queue compares the model forecast with; and weather
forecasts from the day after its weather ends through two days after --through, so they
cover every local hour of tomorrow, the daily job's target day, which ends as late as
08:00 UTC the day after. Observed weather stops at yesterday, the latest the Historical
Weather API has. The snapshot itself
never changes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from grid_forecast import open_meteo, snapshot

LIVE_DIR = snapshot.SNAPSHOT_DIR.parent / "live"
DAY = timedelta(days=1)


@dataclass(frozen=True)
class Windows:
    demand: tuple[date, date]
    weather_forecast: tuple[date, date]
    weather_observed: tuple[date, date]


def windows(through: date, today: date) -> Windows:
    if through <= snapshot.END:
        raise ValueError(f"--through must be after the snapshot's end, {snapshot.END}")
    weather_start = snapshot.WEATHER_END + DAY
    return Windows(
        demand=(snapshot.END + DAY, through + DAY),  # tomorrow: the operator forecast, no demand yet
        weather_forecast=(weather_start, through + 2 * DAY),  # tomorrow's last local hours are UTC the day after
        weather_observed=(weather_start, min(through + DAY, today - DAY)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=LIVE_DIR)
    parser.add_argument("--through", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    w = windows(args.through, date.today())
    args.out.mkdir(parents=True, exist_ok=True)
    demand = snapshot.demand(*w.demand)
    demand.to_parquet(args.out / snapshot.DEMAND_FILE, index=False)
    print(f"demand: {len(demand)} rows, Data Dates {w.demand[0]} to {w.demand[1]} (as far as EIA has posted)")
    for kind, (start, end) in {open_meteo.FORECAST: w.weather_forecast, open_meteo.OBSERVED: w.weather_observed}.items():
        if start > end:
            print(f"weather {kind}: nothing new yet")
            continue
        df = snapshot.weather(kind, start, end)
        df.to_parquet(args.out / snapshot.WEATHER_FILES[kind], index=False)
        print(f"weather {kind}: {len(df)} rows, UTC {start} to {end}")


if __name__ == "__main__":
    main()
