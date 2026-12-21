"""Raw and feature validation: row rules drop hours, batch rules stop the pipeline."""

from datetime import date

import pandas as pd
import pytest

from grid_forecast import data, features, validation

RULES = validation.rules()


def hours(rows):
    """Demand rows in data.hourly's shape from (operator, demand, operator_forecast) tuples."""
    times = pd.date_range("2025-01-01 01:00", periods=len(rows), freq="h", tz="UTC")
    return pd.DataFrame({
        "operator": [r[0] for r in rows], "target_day": date(2025, 1, 1), "hour": range(1, len(rows) + 1),
        "time_utc": times, "demand": [r[1] for r in rows], "operator_forecast": [r[2] for r in rows],
    })[data.HOURLY_COLUMNS]


def test_rules_come_from_config():
    assert RULES.plausible_demand["NEVP"] == (1000, 12000)
    assert list(RULES.demand_to_operator_forecast) == ["SRP"]


def test_row_rules():
    rows = hours([
        ("NEVP", 5000.0, 5000.0),     # fine
        ("NEVP", None, 5000.0),       # missing
        ("NEVP", 0.0, 5000.0),        # implausible: zero
        ("NEVP", 68000.0, 6000.0),    # implausible: an extra digit
        ("SRP", 3000.0, 4500.0),      # demand a third below SRP's forecast
        ("SRP", 3000.0, None),        # no forecast: not checked against it
        ("PSCO", 5000.0, 3800.0),     # PSCO's forecast runs low; the ratio rule is off for PSCO
    ])
    failed = validation.row_failures(rows, RULES)
    assert failed.any(axis=1).tolist() == [False, True, True, True, True, False, False]
    assert failed["demand_missing"].tolist() == [False, True, False, False, False, False, False]
    assert failed["demand_off_operator_forecast"].tolist() == [False, False, False, False, True, False, False]


@pytest.fixture(scope="module")
def snapshot_raw(tmp_path_factory):
    hourly, weather = data.load()
    validator = validation.Validator(tmp_path_factory.mktemp("state"))
    return hourly, weather, validator, validation.raw(hourly, weather, validator)


def test_raw_validation_catches_the_snapshots_mess(snapshot_raw):
    hourly, _, validator, result = snapshot_raw
    dropped = result.dropped
    assert dropped.loc["NEVP", "demand_implausible"] == 39      # zeros and ~68,000 MW spikes
    assert dropped.loc["PSCO", "demand_implausible"] == 7       # negative demand and a spike
    assert dropped.loc["SRP", "demand_off_operator_forecast"] > 500
    assert dropped.loc[["ERCOT", "PJM", "PSCO", "NEVP", "CAISO"], "demand_off_operator_forecast"].eq(0).all()
    assert len(result.kept) == len(hourly) - dropped["dropped"].sum()
    assert validator.data_docs.exists()


def test_great_expectations_and_the_filter_count_the_same_rows(snapshot_raw):
    _, _, _, result = snapshot_raw
    rows = result.checks.loc[result.checks["suite"] == "raw_demand_rows"]
    implausible = rows.loc[rows["column"].eq("demand") & rows["operator"].notna()].set_index("operator")["rows caught"]
    assert implausible.astype(int).to_dict() == result.dropped["demand_implausible"].to_dict()
    ratio = rows.loc[rows["column"].eq(validation.RATIO)].set_index("operator")["rows caught"]
    assert int(ratio["SRP"]) == result.dropped.loc["SRP", "demand_off_operator_forecast"]
    missing = rows.loc[rows["check"].eq("expect_column_values_to_not_be_null"), "rows caught"]
    assert int(missing.iloc[0]) == result.dropped["demand_missing"].sum()


def test_batch_checks_pass_on_the_snapshot(snapshot_raw):
    checks = snapshot_raw[3].checks
    assert checks.loc[checks["suite"] != "raw_demand_rows", "passed"].all()


def test_a_duplicated_hour_stops_the_pipeline(snapshot_raw):
    hourly, weather, validator, _ = snapshot_raw
    with pytest.raises(validation.ValidationFailed, match="raw_demand_batch"):
        validation.raw(pd.concat([hourly, hourly.head(1)], ignore_index=True), weather, validator)


def test_the_feature_table_passes_and_starts_with_the_weather(snapshot_raw):
    _, weather, validator, result = snapshot_raw
    table = features.table(result.kept, weather)
    checks = validation.feature_table(table, validator)
    assert checks["passed"].all()
    with pytest.raises(validation.ValidationFailed, match="features"):
        validation.feature_table(table.assign(temperature_2m=None), validator)
