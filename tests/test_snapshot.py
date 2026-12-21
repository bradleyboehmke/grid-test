"""The committed snapshot holds what the build promised."""

from datetime import date

import pandas as pd
import pytest

from grid_forecast import config, eia930, open_meteo, snapshot


@pytest.fixture(scope="module")
def demand():
    return pd.read_parquet(snapshot.SNAPSHOT_DIR / snapshot.DEMAND_FILE)


def test_demand_window_is_exact(demand):
    dates = eia930.data_dates(demand)
    assert (dates.min(), dates.max()) == (date(2023, 12, 1), date(2026, 11, 30))


def test_demand_holds_every_operator_and_only_the_columns_used(demand):
    assert set(demand["Balancing Authority"]) == {o.eia_code for o in config.operators()}
    assert list(demand.columns) == eia930.COLUMNS


def test_demand_keeps_the_real_mess(demand):
    assert demand["Demand (MW)"].isna().any()
    assert demand.duplicated(["Balancing Authority", "Local Time at End of Hour"]).any()  # DST


@pytest.mark.parametrize("kind", [open_meteo.FORECAST, open_meteo.OBSERVED])
def test_weather_covers_every_operator_from_february_2024(kind):
    weather = pd.read_parquet(snapshot.SNAPSHOT_DIR / snapshot.WEATHER_FILES[kind])
    assert list(weather.columns) == ["operator", "time_utc", *open_meteo.VARIABLES]
    assert set(weather["operator"]) == {o.name for o in config.operators()}
    first, last = weather["time_utc"].min(), weather["time_utc"].max()
    assert first == pd.Timestamp("2024-02-01T00:00", tz="UTC")
    assert last == pd.Timestamp("2026-12-01T23:00", tz="UTC")
