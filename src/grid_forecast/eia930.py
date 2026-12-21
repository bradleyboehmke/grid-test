"""EIA-930 hourly balance files: demand and each operator's own day-ahead forecast.

EIA publishes one CSV per half-year at a stable URL, with no key. Rows are kept raw:
EIA's own column names and values, so validation still meets the real mess (missing
hours, DST duplicates, zero or negative demand).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import IO

import pandas as pd

BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"

COLUMNS = [
    "Balancing Authority",
    "Data Date",
    "Hour Number",
    "Local Time at End of Hour",
    "UTC Time at End of Hour",
    "Demand Forecast (MW)",
    "Demand (MW)",
]

_DTYPES = {
    "Balancing Authority": "string",
    "Data Date": "string",
    "Hour Number": "Int64",
    "Local Time at End of Hour": "string",
    "UTC Time at End of Hour": "string",
    "Demand Forecast (MW)": "Float64",
    "Demand (MW)": "Float64",
}


def six_month_files(start: date, end: date) -> list[str]:
    """Names of the half-year files that cover start..end, oldest first."""
    names = []
    year, half = start.year, 0 if start.month <= 6 else 1
    while (year, half) <= (end.year, 0 if end.month <= 6 else 1):
        names.append(f"EIA930_BALANCE_{year}_{'Jan_Jun' if half == 0 else 'Jul_Dec'}.csv")
        year, half = (year, 1) if half == 0 else (year + 1, 0)
    return names


def file_url(name: str) -> str:
    return BASE_URL + name


def read_balance_file(source: str | Path | IO, codes: list[str]) -> pd.DataFrame:
    """Rows for the given EIA codes, only the columns used, values as EIA wrote them."""
    df = pd.read_csv(source, usecols=COLUMNS, dtype=_DTYPES, thousands=",")
    return df.loc[df["Balancing Authority"].isin(codes), COLUMNS].reset_index(drop=True)


def data_dates(df: pd.DataFrame) -> pd.Series:
    """EIA's Data Date (the local calendar day that hours 1-24 belong to) as dates."""
    return pd.to_datetime(df["Data Date"], format="%m/%d/%Y").dt.date


def within(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Rows whose EIA Data Date falls in start..end, inclusive."""
    d = data_dates(df)
    return df.loc[(d >= start) & (d <= end)].reset_index(drop=True)


def fetch(name: str, codes: list[str], cache_dir: Path | None = None) -> pd.DataFrame:
    """Read one half-year file, from cache_dir if it holds a copy, else from EIA."""
    import io

    import requests

    if cache_dir is not None and (cache_dir / name).exists():
        return read_balance_file(cache_dir / name, codes)
    response = requests.get(file_url(name), timeout=300)
    response.raise_for_status()
    return read_balance_file(io.BytesIO(response.content), codes)
