"""Level 1's daily batch job: forecast the next target day with the champion, and score the days before it.

    python -m grid_forecast.batch [--live] [--today YYYY-MM-DD] [--since YYYY-MM-DD] [--no-reports]

Run at the issue time, 13:00 US Eastern, each day. `today` is that day's date in US
Eastern time (by default, now), and the target day is the day after. One run:

1. Scores every logged forecast whose target day is over (before today) and has no
   actuals yet, against the demand reported by now. A forecast is scored once: later
   revisions of the same hour don't rescore it.
2. Forecasts every target hour of the target day with the registry's champion, and adds
   it to the prediction log. A target day is forecast once; a second run leaves it alone.
3. Writes Evidently's drift and performance reports (grid_forecast.monitor).

The prediction log keeps the model forecast and the served forecast. They are the same
until a review overrides one with the operator forecast, and both are scored. It also
keeps the naive forecast and, once scored, the actuals and the operator forecast.

Everything is written in the pipeline's state folder (the repository, or the folder
GRID_FORECAST_STATE names): predictions/prediction_log.parquet and reports/. For a day
after the snapshot, run `python -m grid_forecast.refresh` first and pass --live.

--since replays the job for each day from that date through --today, as backfill does:
the way to fill a prediction log on the snapshot for the monitoring app and review queue.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import pandas as pd

from grid_forecast import data, features, model, monitor, pipeline, registry

LOG_FILE = Path("predictions") / "prediction_log.parquet"
REPORTS_DIR = Path("reports")
LOG_COLUMNS = ["operator", "target_day", "hour", "time_utc", "issued_on", "model_version", "model_forecast",
               "served_forecast", "naive_forecast", "actual", "operator_forecast", "scored_on"]


def issue_date(now: datetime | None = None) -> date:
    """The date of the issue time: today, in US Eastern time."""
    return (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(features.ISSUE_TIME_ZONE)).date()


def read_log(state: Path) -> pd.DataFrame:
    path = state / LOG_FILE
    if not path.exists():
        return pd.DataFrame({c: pd.Series(dtype="object") for c in LOG_COLUMNS})
    return pd.read_parquet(path)


def write_log(log: pd.DataFrame, state: Path) -> None:
    path = state / LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    log.to_parquet(path, index=False)


def score(log: pd.DataFrame, demand: pd.DataFrame, today: date) -> pd.DataFrame:
    """Fill in actuals and the operator forecast for unscored hours of target days before today."""
    log = log.copy()
    due = log["actual"].isna() & (log["target_day"] < today)
    if not due.any():
        return log
    reported = demand.dropna(subset=["demand"]).set_index(["operator", "time_utc"])
    at = pd.MultiIndex.from_frame(log.loc[due, ["operator", "time_utc"]])
    found = reported.reindex(at)
    have = found["demand"].notna().to_numpy()
    rows = log.index[due][have]
    log.loc[rows, "actual"] = found["demand"].to_numpy()[have]
    log.loc[rows, "operator_forecast"] = found["operator_forecast"].to_numpy()[have]
    log["scored_on"] = log["scored_on"].astype("object")
    log.loc[rows, "scored_on"] = today
    return log


def forecast(booster: lgb.Booster, version: str, today: date, demand: pd.DataFrame,
             weather: pd.DataFrame) -> pd.DataFrame:
    """Prediction-log rows for the target day after today, not yet scored."""
    out = model.forecast(booster, today + timedelta(days=1), demand, weather)
    out.insert(len(features.KEYS), "issued_on", today)
    out.insert(len(features.KEYS) + 1, "model_version", version)
    out["served_forecast"] = out["model_forecast"]  # until a review overrides it
    out = out.assign(actual=float("nan"), operator_forecast=float("nan"), scored_on=None)
    return out[LOG_COLUMNS]


@dataclass
class Day:
    today: date
    target_day: date
    model_version: str
    forecast: pd.DataFrame          # this target day's rows of the prediction log
    already_forecast: bool          # the target day was in the log already, so it was left alone
    scored: int                     # hours scored by this run
    reports: dict[str, Path] = field(default_factory=dict)


def _run(today: date, champion: tuple[lgb.Booster, str], demand: pd.DataFrame, weather: pd.DataFrame,
         state: Path, reports: bool) -> Day:
    booster, version = champion
    target_day = today + timedelta(days=1)
    log = read_log(state)
    unscored = int(log["actual"].isna().sum())
    log = score(log, demand, today)
    scored = unscored - int(log["actual"].isna().sum())
    already = bool((log["target_day"] == target_day).any())
    if not already:
        new = forecast(booster, version, today, demand, weather)
        log = new if log.empty else pd.concat([log, new], ignore_index=True)
    write_log(log, state)
    day = Day(today, target_day, version, log.loc[log["target_day"] == target_day].reset_index(drop=True),
              already, scored)
    if reports:
        day.reports = monitor.write_reports(log, demand, weather, today, state / REPORTS_DIR)
    return day


def daily(today: date | None = None, state: Path | None = None, live: bool = False,
          loaded: tuple[pd.DataFrame, pd.DataFrame] | None = None, reports: bool = True) -> Day:
    """One day's run. loaded is (demand, weather) from data.load, if it's already in memory."""
    state = state or pipeline.state_dir()
    champion = registry.require_champion(state)
    demand, weather = loaded or data.load(live=live)
    return _run(today or issue_date(), champion, demand, weather, state, reports)


def backfill(first: date, last: date, state: Path | None = None, live: bool = False,
             loaded: tuple[pd.DataFrame, pd.DataFrame] | None = None, reports: bool = True) -> list[Day]:
    """The daily job as it would have run on each day first..last, with reports on the last day only
    (none if reports is False).

    Forecasts use only what was available at each day's issue time, so this replays the
    job on the snapshot: the way to see monitoring work without waiting for real days.
    """
    state = state or pipeline.state_dir()
    champion = registry.require_champion(state)
    demand, weather = loaded or data.load(live=live)
    days = pd.date_range(first, last).date
    return [_run(d, champion, demand, weather, state, reports=reports and d == last) for d in days]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="add data/live, fetched by grid_forecast.refresh")
    parser.add_argument("--today", type=date.fromisoformat, default=None,
                        help="the issue time's date (default: today in US Eastern time); 2026-11-29 forecasts "
                             "the snapshot's last day")
    parser.add_argument("--since", type=date.fromisoformat, default=None,
                        help="replay the job for each day from this date through --today, reports on the last only")
    parser.add_argument("--no-reports", action="store_true", help="skip the Evidently reports")
    args = parser.parse_args(argv)
    try:
        if args.since:
            days = backfill(args.since, args.today or issue_date(), live=args.live, reports=not args.no_reports)
        else:
            days = [daily(args.today, live=args.live, reports=not args.no_reports)]
    except (RuntimeError, ValueError) as e:
        parser.exit(1, f"{e}\n")
    if not days:
        parser.exit(1, "--since must not be after --today\n")
    day = days[-1]
    if len(days) > 1:
        print(f"Replayed the job for {len(days)} days, {days[0].today} to {day.today}.")
    print(f"Scored {sum(d.scored for d in days)} hours of earlier forecasts.")
    note = " (already forecast; left as it was)" if day.already_forecast else ""
    print(f"Model forecast (MW) by champion version {day.model_version} for target day {day.target_day}{note}, "
          "by target hour:")
    print(day.forecast.pivot(index="hour", columns="operator", values="model_forecast").round(0).to_string())
    for name, path in day.reports.items():
        print(f"{name} report: {path}")


if __name__ == "__main__":
    main()
