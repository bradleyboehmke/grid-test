from datetime import date
from pathlib import Path

import pytest

from grid_forecast import eia930

FIXTURE = Path(__file__).parent / "fixtures" / "eia930_balance_sample.csv"


def test_six_month_files_cover_the_window():
    assert eia930.six_month_files(date(2023, 12, 1), date(2024, 7, 2)) == [
        "EIA930_BALANCE_2023_Jul_Dec.csv",
        "EIA930_BALANCE_2024_Jan_Jun.csv",
        "EIA930_BALANCE_2024_Jul_Dec.csv",
    ]


def test_six_month_files_within_one_half_year():
    assert eia930.six_month_files(date(2026, 12, 1), date(2026, 12, 14)) == [
        "EIA930_BALANCE_2026_Jul_Dec.csv"
    ]


def test_file_url_points_at_eias_grid_monitor():
    assert eia930.file_url("EIA930_BALANCE_2024_Jan_Jun.csv") == (
        "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jan_Jun.csv"
    )


@pytest.fixture
def raw():
    return eia930.read_balance_file(FIXTURE, codes=["ERCO", "SRP", "CISO"])


def test_keeps_only_the_columns_used(raw):
    assert list(raw.columns) == eia930.COLUMNS


def test_keeps_only_the_requested_operators(raw):
    assert set(raw["Balancing Authority"]) == {"ERCO", "SRP", "CISO"}


def test_values_are_unchanged(raw):
    row = raw[(raw["Balancing Authority"] == "ERCO") & (raw["Data Date"] == "12/01/2023")].iloc[0]
    assert row["Hour Number"] == 1
    assert row["Local Time at End of Hour"] == "12/01/2023 1:00:00 AM"
    assert row["UTC Time at End of Hour"] == "12/01/2023 7:00:00 AM"
    assert row["Demand Forecast (MW)"] == 39906
    assert row["Demand (MW)"] == 39006


def test_window_filters_on_eias_data_date(raw):
    # Hour 24 of 11/30 ends at midnight local on 12/01, but its data date is 11/30.
    kept = eia930.within(raw, date(2023, 12, 1), date(2023, 12, 30))
    assert set(kept["Data Date"]) == {"12/01/2023"}
