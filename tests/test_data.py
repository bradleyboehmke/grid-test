"""Raw EIA-930 rows become one tidy table: an operator's target hour per row."""

from datetime import date

import pandas as pd
import pytest

from grid_forecast import data, eia930, snapshot


def raw(rows):
    return pd.DataFrame(rows, columns=eia930.COLUMNS).astype(
        {"Hour Number": "Int64", "Demand Forecast (MW)": "Float64", "Demand (MW)": "Float64"}
    )


def test_hourly_names_operators_and_parses_times():
    out = data.hourly(raw([["ERCO", "11/03/2024", 25, "11/04/2024 12:00:00 AM", "11/04/2024 6:00:00 AM", 47249.0, 49788.0]]))
    row = out.iloc[0]
    assert list(out.columns) == ["operator", "target_day", "hour", "time_utc", "demand", "operator_forecast"]
    assert (row.operator, row.target_day, row.hour) == ("ERCOT", date(2024, 11, 3), 25)
    assert row.time_utc == pd.Timestamp("2024-11-04T06:00", tz="UTC")
    assert (row.demand, row.operator_forecast) == (49788.0, 47249.0)


def test_hourly_keeps_missing_and_nonpositive_demand():
    out = data.hourly(raw([
        ["NEVP", "01/01/2025", 1, "01/01/2025 1:00:00 AM", "01/01/2025 9:00:00 AM", None, 0.0],
        ["NEVP", "01/01/2025", 2, "01/01/2025 2:00:00 AM", "01/01/2025 10:00:00 AM", 3500.0, None],
    ]))
    assert len(out) == 2
    assert out["demand"].iloc[0] == 0 and pd.isna(out["demand"].iloc[1])
    assert pd.isna(out["operator_forecast"].iloc[0])


def test_hourly_orders_by_operator_then_time():
    out = data.hourly(raw([
        ["PJM", "01/01/2025", 2, "01/01/2025 2:00:00 AM", "01/01/2025 7:00:00 AM", 1.0, 1.0],
        ["ERCO", "01/01/2025", 1, "01/01/2025 1:00:00 AM", "01/01/2025 7:00:00 AM", 1.0, 1.0],
        ["PJM", "01/01/2025", 1, "01/01/2025 1:00:00 AM", "01/01/2025 6:00:00 AM", 1.0, 1.0],
    ]))
    assert list(zip(out.operator, out.hour)) == [("ERCOT", 1), ("PJM", 1), ("PJM", 2)]


def test_load_adds_live_rows_after_the_snapshot(tmp_path):
    snap, live = tmp_path / "snapshot", tmp_path / "live"
    snap.mkdir(), live.mkdir()
    one = raw([["PJM", "11/30/2026", 1, "11/30/2026 1:00:00 AM", "11/30/2026 6:00:00 AM", 1.0, 1.0]])
    two = raw([["PJM", "12/01/2026", 1, "12/01/2026 1:00:00 AM", "12/01/2026 6:00:00 AM", 2.0, 2.0]])
    one.to_parquet(snap / snapshot.DEMAND_FILE)
    two.to_parquet(live / snapshot.DEMAND_FILE)
    weather = pd.DataFrame({"operator": ["PJM"], "time_utc": [pd.Timestamp("2026-11-30T06:00", tz="UTC")],
                            "temperature_2m": [40.0], "relative_humidity_2m": [50.0], "cloud_cover": [10.0]})
    weather.to_parquet(snap / snapshot.WEATHER_FILES["forecast"])
    demand, wx = data.load(live=True, snapshot_dir=snap, live_dir=live)
    assert list(demand.target_day) == [date(2026, 11, 30), date(2026, 12, 1)]
    assert len(wx) == 1  # live holds no weather yet, so only the snapshot's
    assert list(data.load(snapshot_dir=snap, live_dir=live)[0].target_day) == [date(2026, 11, 30)]  # snapshot only by default


@pytest.fixture(scope="module")
def snapshot_hourly():
    return data.load()[0]


def test_snapshot_has_one_row_per_operator_and_utc_hour(snapshot_hourly):
    assert not snapshot_hourly.duplicated(["operator", "time_utc"]).any()
