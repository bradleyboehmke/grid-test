"""Weather forecasts and observed weather from Open-Meteo, for each weather point, with no key.

Two archives, kept apart on purpose:

- FORECAST: the Previous Runs API's `_previous_day2` values, the forecast made 48 hours
  before each hour. The model trains and predicts on these (docs/adr/0001).
- OBSERVED: the Historical Weather API (reanalysis of what happened). Only stage 8's
  flawed variant uses it.

Not the Historical Forecast API: it stitches the first hours of each model run, which
is close to observed weather. Open-Meteo data is CC BY 4.0; the free API is for
non-commercial use.
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests

from grid_forecast.config import WeatherPoint

FORECAST = "forecast"
OBSERVED = "observed"

URLS = {
    FORECAST: "https://previous-runs-api.open-meteo.com/v1/forecast",
    OBSERVED: "https://archive-api.open-meteo.com/v1/archive",
}
_SUFFIX = {FORECAST: "_previous_day2", OBSERVED: ""}

VARIABLES = ["temperature_2m", "relative_humidity_2m", "cloud_cover"]
UNITS = {"temperature_unit": "fahrenheit"}


def request(kind: str, point: WeatherPoint, start: date, end: date) -> tuple[str, dict]:
    params = {
        "latitude": point.latitude,
        "longitude": point.longitude,
        "hourly": ",".join(v + _SUFFIX[kind] for v in VARIABLES),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "GMT",
        **UNITS,
    }
    return URLS[kind], params


def parse(payload: dict, operator: str) -> pd.DataFrame:
    """One row per UTC hour, with the same columns for forecast and observed weather."""
    hourly = payload["hourly"]
    df = pd.DataFrame({"time_utc": pd.to_datetime(hourly["time"], utc=True)})
    for v in VARIABLES:
        key = next((k for k in hourly if k in (v, v + _SUFFIX[FORECAST])), None)
        if key is None:
            raise KeyError(f"Open-Meteo response has no {v}")
        df[v] = pd.array(hourly[key], dtype="Float64")
    df.insert(0, "operator", pd.array([operator] * len(df), dtype="string"))
    return df


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """start..end split at calendar years, to keep each request small."""
    chunks, s = [], start
    while s <= end:
        e = min(date(s.year, 12, 31), end)
        chunks.append((s, e))
        s = date(s.year + 1, 1, 1)
    return chunks


def fetch(kind: str, operator: str, point: WeatherPoint, start: date, end: date) -> pd.DataFrame:
    frames = []
    for s, e in year_chunks(start, end):
        frames.append(parse(_get(kind, operator, point, s, e), operator))
    return pd.concat(frames, ignore_index=True)


RETRIES = 6  # for rate limits (429), server errors and dropped connections; waits grow 15 s, 30 s, 60 s...


def _get(kind: str, operator: str, point: WeatherPoint, start: date, end: date) -> dict:
    url, params = request(kind, point, start, end)
    for attempt in range(RETRIES):
        try:
            response = requests.get(url, params=params, timeout=120)
            if response.status_code == 200:
                return response.json()
            problem = f"{response.status_code} {response.text[:200]}"
            if response.status_code != 429 and response.status_code < 500:
                break  # a request Open-Meteo won't ever answer, such as a date out of range
        except (requests.RequestException, ValueError) as error:  # dropped connection or cut-off body
            problem = repr(error)
        if attempt < RETRIES - 1:
            time.sleep(15 * 2**attempt)
    raise RuntimeError(f"Open-Meteo {kind} {operator} {start}..{end}: {problem}")
