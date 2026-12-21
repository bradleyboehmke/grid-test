"""Level 2's review queue: operator target days whose model forecast a person accepts or overrides.

For each target day in the prediction log that isn't scored yet, each operator's day is
compared with the operator forecast EIA has posted for it (before the issue time). A day
whose difference is above the threshold in config/review.yaml waits in the queue. The model
forecast is served until a person decides; a day nobody reviews leaves the queue once it is
scored. One review covers one operator's whole target day:

- accept: the model forecast stays the served forecast.
- override: the operator forecast becomes the served forecast for every hour of that
  operator's target day that has one. Hours without one keep the model forecast.

The model forecast is never changed, and both are scored once actuals arrive, so the
prediction log shows whether reviews helped. Each decision is logged to
predictions/reviews.parquet in the pipeline's state folder, beside the prediction log.
A day is reviewed once, and only until it is scored.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from grid_forecast import batch, config, evaluate, monitor

SETTINGS_FILE = config.CONFIG_DIR / "review.yaml"
REVIEWS_FILE = Path("predictions") / "reviews.parquet"
REVIEW_COLUMNS = ["operator", "target_day", "decision", "difference", "reviewer", "decided_at"]
DECISIONS = ("accept", "override")


def settings(path: Path = SETTINGS_FILE) -> dict:
    return yaml.safe_load(path.read_text())


def read_reviews(state: Path) -> pd.DataFrame:
    path = state / REVIEWS_FILE
    if not path.exists():
        return pd.DataFrame({c: pd.Series(dtype="object") for c in REVIEW_COLUMNS})
    return pd.read_parquet(path)


def _posted(log: pd.DataFrame, demand: pd.DataFrame) -> pd.Series:
    """The operator forecast posted for each row of the log, from the demand table, or NaN."""
    posted = demand.set_index(["operator", "time_utc"])["operator_forecast"]
    posted = posted[~posted.index.duplicated()]
    at = pd.MultiIndex.from_frame(log[["operator", "time_utc"]])
    return pd.Series(posted.reindex(at).to_numpy(dtype=float), index=log.index)


def _unscored_days(log: pd.DataFrame) -> pd.DataFrame:
    """Rows of operator target days that have no hour scored yet."""
    scored = log.groupby(["operator", "target_day"])["actual"].transform(lambda a: a.notna().any())
    return log.loc[~scored.astype(bool)]


def differences(log: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """For each operator target day not yet scored: its difference from the operator forecast (%),
    with the hours it has and the hours that could be compared. NaN when none could."""
    rows = _unscored_days(log).copy()
    rows["posted"] = _posted(rows, demand)
    rows["gap"] = (rows["model_forecast"] - rows["posted"]).abs() / rows["model_forecast"] * 100
    grouped = rows.groupby(["target_day", "operator"], sort=False)
    out = grouped.agg(issued_on=("issued_on", "first"), model_version=("model_version", "first"),
                      hours=("hour", "size"), hours_compared=("posted", "count"), difference=("gap", "mean"))
    out = out.reset_index()[["operator", "target_day", "issued_on", "model_version", "hours", "hours_compared",
                             "difference"]]
    order = {o.name: i for i, o in enumerate(config.operators())}
    return out.sort_values(["target_day", "operator"], key=lambda c: c.map(order) if c.name == "operator" else c,
                           ignore_index=True)


def queue(log: pd.DataFrame, demand: pd.DataFrame, reviews: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Operator target days not yet scored or reviewed whose difference is above threshold."""
    d = differences(log, demand)
    decided = set(zip(reviews["operator"], reviews["target_day"]))
    waiting = pd.Series([(o, t) not in decided for o, t in zip(d["operator"], d["target_day"])], index=d.index,
                        dtype=bool)
    return d.loc[(d["difference"] > threshold) & waiting].reset_index(drop=True)


def hourly(log: pd.DataFrame, demand: pd.DataFrame, operator: str, target_day: date) -> pd.DataFrame:
    """One operator target day, hour by hour: the model, served, naive and operator forecasts."""
    rows = log.loc[(log["operator"] == operator) & (log["target_day"] == target_day)].sort_values("hour")
    rows = rows.assign(operator_forecast=rows["operator_forecast"].fillna(_posted(rows, demand)))
    return rows.rename(columns=monitor.BY_COLUMN)[["hour", "time_utc", *monitor.FORECASTS]].reset_index(drop=True)


def decide(state: Path, demand: pd.DataFrame, operator: str, target_day: date, decision: str,
           reviewer: str = "", now: datetime | None = None) -> dict:
    """Log a person's decision on one operator's target day, and on override, change its served forecast.

    Raises ValueError if the decision isn't accept or override, or if the day isn't in the
    prediction log, is already scored or reviewed, or (to override) has no operator forecast.
    """
    if decision not in DECISIONS:
        raise ValueError(f"A review decides accept or override, not {decision!r}.")
    log = batch.read_log(state)
    day = (log["operator"] == operator) & (log["target_day"] == target_day)
    if not day.any():
        raise ValueError(f"{operator} on {target_day} is not in the prediction log.")
    if log.loc[day, "actual"].notna().any():
        raise ValueError(f"{operator} on {target_day} is already scored, so it can't be reviewed.")
    reviews = read_reviews(state)
    if ((reviews["operator"] == operator) & (reviews["target_day"] == target_day)).any():
        raise ValueError(f"{operator} on {target_day} was already reviewed.")
    difference = differences(log.loc[day], demand)["difference"].iloc[0]
    if decision == "override":
        posted = _posted(log.loc[day], demand)
        if posted.isna().all():
            raise ValueError(f"{operator} on {target_day} has no operator forecast to serve.")
        posted = posted.dropna()
        log.loc[posted.index, "served_forecast"] = posted
        batch.write_log(log, state)
    entry = {"operator": operator, "target_day": target_day, "decision": decision,
             "difference": float(difference), "reviewer": reviewer,
             "decided_at": pd.Timestamp(now or datetime.now(timezone.utc))}
    new = pd.DataFrame([entry], columns=REVIEW_COLUMNS)
    reviews = new if reviews.empty else pd.concat([reviews, new], ignore_index=True)
    path = state / REVIEWS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    reviews.to_parquet(path, index=False)
    return entry


def outcomes(log: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Did review help? For reviewed operator days scored so far, by decision: the days, and the
    MAPE (%) of the model and served forecasts on the same hours."""
    keys = ["operator", "target_day"]
    rows = log.merge(reviews[[*keys, "decision"]], on=keys)
    errors = evaluate.percentage_errors(rows.rename(columns=monitor.BY_COLUMN), ["model forecast", "served forecast"],
                                        actual="actual")
    rows = rows.loc[errors.index]
    out = errors.groupby(rows["decision"]).mean()
    out.insert(0, "days", rows.drop_duplicates([*keys, "decision"]).groupby("decision").size())
    return out.rename_axis("decision")
