"""Monitoring the daily forecasts: how good they were once actuals arrived, and whether the inputs drifted.

The daily job (grid_forecast.batch) calls write_reports after each run. Settings are in
config/monitoring.yaml. Every function takes `today`, the date of the issue time, and
looks at the window_days target days before it, or, for drift, ending with the target
day just forecast.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset, RegressionPreset

from grid_forecast import config, evaluate, features, model, snapshot

SETTINGS_FILE = config.CONFIG_DIR / "monitoring.yaml"
FORECASTS = {"model forecast": "model_forecast", "served forecast": "served_forecast",
             "naive forecast": "naive_forecast", "operator forecast": "operator_forecast"}
BY_COLUMN = {v: k for k, v in FORECASTS.items()}  # prediction-log column -> forecast name
CALENDAR = ["operator", "hour", "day_of_week", "day_of_year", "holiday"]
DRIFT_COLUMNS = [f for f in features.FEATURES if f not in CALENDAR]  # weather and lagged demand


def settings(path: Path = SETTINGS_FILE) -> dict:
    return yaml.safe_load(path.read_text())


def _operators(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(operator=pd.Categorical(rows["operator"], categories=[o.name for o in config.operators()]))


def scored(log: pd.DataFrame, today: date, window_days: int) -> pd.DataFrame:
    """Rows of the prediction log scored so far, for the window_days target days before today."""
    days = log["target_day"].between(today - timedelta(days=window_days), today - timedelta(days=1))
    return _operators(log.loc[days & log["actual"].notna()])


def performance(log: pd.DataFrame, today: date, window_days: int) -> pd.DataFrame:
    """MAPE (%) by operator for the model and served forecasts and both yardsticks, on the same hours,
    with the number of target days and hours scored."""
    rows = scored(log, today, window_days).rename(columns=BY_COLUMN)
    out = evaluate.mape_by_operator(rows, list(FORECASTS), actual="actual")
    days = rows.groupby("operator", observed=True)["target_day"].nunique()
    out.insert(len(FORECASTS), "days", days.reindex(out.index))
    out.index = out.index.astype(str)
    return out


def daily_errors(log: pd.DataFrame) -> pd.DataFrame:
    """MAPE (%) of each target day scored so far, by operator, for the model and served forecasts
    and both yardsticks: one row per operator, target day and forecast, all on the same hours."""
    rows = _operators(log).rename(columns=BY_COLUMN)
    errors = evaluate.percentage_errors(rows, list(FORECASTS), actual="actual")
    errors[["operator", "target_day"]] = rows.loc[errors.index, ["operator", "target_day"]]
    grouped = errors.groupby(["operator", "target_day"], observed=True)
    out = grouped[list(FORECASTS)].mean().assign(hours=grouped.size()).reset_index()
    out = out.melt(id_vars=["operator", "target_day", "hours"], var_name="forecast", value_name="mape")
    out["operator"] = out["operator"].astype(str)
    return out[["operator", "target_day", "forecast", "mape", "hours"]]


def performance_report(log: pd.DataFrame, today: date, window_days: int) -> Snapshot:
    """Evidently's regression report for each forecast, on the scored hours of the window."""
    rows = scored(log, today, window_days)
    rows = rows.loc[(rows["actual"] > 0) & rows[list(FORECASTS.values())].notna().all(axis=1)]
    rows = rows.sort_values(["operator", "time_utc"])  # so its plots run through one operator, then the next
    rows = rows.assign(operator=rows["operator"].astype(str))[["operator", "actual", *FORECASTS.values()]]
    definition = DataDefinition(
        numerical_columns=["actual", *FORECASTS.values()], categorical_columns=["operator"],
        regression=[Regression(name=name, target="actual", prediction=column) for name, column in FORECASTS.items()])
    report = Report([RegressionPreset(regression_name=name) for name in FORECASTS])
    return report.run(Dataset.from_pandas(rows, definition), metadata={"window": f"{window_days} days before {today}"})


def drift_report(log: pd.DataFrame, demand: pd.DataFrame, weather: pd.DataFrame, today: date,
                 window_days: int) -> Snapshot:
    """Evidently's drift report: the inputs of the last window_days target days forecast, against
    the inputs of the snapshot's holdout. That reference is fixed on purpose: it is the six weeks
    the first champion was judged on, and it doesn't move when a retrain on live data does."""
    last = today + timedelta(days=1)
    recent = log.loc[log["target_day"].between(last - timedelta(days=window_days - 1), last), features.KEYS]
    first_held = snapshot.END - timedelta(days=model.settings()["holdout_days"] - 1)
    held = demand.loc[demand["target_day"].between(first_held, snapshot.END), features.KEYS]
    current, reference = (features.build(rows.reset_index(drop=True), demand, weather)[DRIFT_COLUMNS]
                          for rows in (recent, held))
    definition = DataDefinition(numerical_columns=DRIFT_COLUMNS)
    report = Report([DataDriftPreset(columns=DRIFT_COLUMNS)])
    return report.run(Dataset.from_pandas(current, definition), Dataset.from_pandas(reference, definition))


def write_reports(log: pd.DataFrame, demand: pd.DataFrame, weather: pd.DataFrame, today: date,
                  folder: Path, window_days: int | None = None) -> dict[str, Path]:
    """Write drift.html, and performance.html once any forecast in the window has been scored."""
    window_days = window_days or settings()["window_days"]
    folder.mkdir(parents=True, exist_ok=True)
    reports = {"drift": drift_report(log, demand, weather, today, window_days)}
    if not scored(log, today, window_days).empty:
        reports["performance"] = performance_report(log, today, window_days)
    paths = {}
    for name, report in reports.items():
        paths[name] = folder / f"{name}.html"
        report.save_html(str(paths[name]))
    return paths
