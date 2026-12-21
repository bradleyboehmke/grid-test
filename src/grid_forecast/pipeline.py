"""Level 1's training pipeline: one command from raw data to a registered, gated model.

    python -m grid_forecast.pipeline [--live]

ingest -> validate raw -> build features -> validate features -> train -> evaluate -> register

- Ingest reads the snapshot, plus data/live with --live.
- Validate raw drops the demand rows that break a row rule and stops on a batch rule
  (config/validation.yaml). Validate features stops on any failure. Both write Data Docs.
- Train fits a candidate on everything before the holdout, the last six weeks.
- Evaluate scores the candidate, the champion, and the naive and operator forecasts on
  the holdout, and applies the promotion gate (config/gate.yaml).
- Register logs the run to MLflow (settings, rows dropped, every score, the gate's
  decision), adds the candidate to the registry, and makes it champion if it passed.
  With --await-approval (level 2's scheduled retraining), a candidate that passed waits
  for a person to approve it with grid_forecast.promote instead; only the first champion,
  when there is none, is made without approval.

Pipeline state (mlflow.db, mlartifacts/ and gx/) goes in the repository, or in the
folder GRID_FORECAST_STATE names.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd

from grid_forecast import config, data, evaluate, features, model, registry, validation

ROOT = config.CONFIG_DIR.parent
YARDSTICKS = {"naive forecast": features.NAIVE, "operator forecast": "operator_forecast"}


def state_dir() -> Path:
    return Path(os.environ.get("GRID_FORECAST_STATE", ROOT))


@dataclass
class Result:
    run_id: str
    version: str              # the candidate's version in the registry
    champion_before: str | None
    decision: evaluate.Decision
    promoted: bool
    scores: pd.DataFrame      # holdout MAPE by operator: candidate, champion, yardsticks
    dropped: pd.DataFrame     # demand rows each row rule caught, by operator
    checks: pd.DataFrame      # every validation check, raw and features
    data_docs: Path


def score(holdout: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """MAPE by operator for each forecast, all on the same hours, with in_gate beside it."""
    scored = holdout.assign(**forecasts, **{k: holdout[v] for k, v in YARDSTICKS.items()})
    out = evaluate.mape_by_operator(scored, [*forecasts, *YARDSTICKS])
    out.index = out.index.astype(str)
    out["in_gate"] = [{o.name: o.in_gate for o in config.operators()}[name] for name in out.index]
    return out


def run(live: bool = False, state: Path | None = None, await_approval: bool = False) -> Result:
    """Train, evaluate and register a candidate. A candidate that passes the gate becomes champion,
    unless await_approval: then it waits for a person to approve it (grid_forecast.promote),
    except when there's no champion yet."""
    state = state or state_dir()
    client = registry.connect(state)
    validator = validation.Validator(state)
    settings, gate_settings = model.settings(), evaluate.gate_settings()

    # Ingest and validate raw data
    hourly, weather = data.load(live=live)
    raw = validation.raw(hourly, weather, validator)

    # Build and validate features
    rows = features.table(raw.kept, weather)
    feature_checks = validation.feature_table(rows, validator)

    # Train a candidate on everything before the holdout
    train, holdout = model.split(rows, settings["holdout_days"])
    candidate = model.train(train, settings)

    # Evaluate: the candidate and champion on the holdout, then the gate
    current = registry.champion(client)
    forecasts = {"candidate": pd.Series(model.predict(candidate, holdout), index=holdout.index)}
    if current is not None:
        forecasts["champion"] = pd.Series(model.predict(current[0], holdout), index=holdout.index)
    scores = score(holdout, forecasts)
    gated = list(scores.index[scores["in_gate"]])
    decision = evaluate.gate(scores["candidate"], scores.get("champion"), gated, gate_settings["max_worse_relative"])

    # Register: log everything, add the candidate to the registry, promote if it passed
    with mlflow.start_run() as active:
        mlflow.log_params({**settings["params"], "num_boost_round": settings["num_boost_round"],
                           "holdout_days": settings["holdout_days"], **gate_settings,
                           "live_data": live, "champion_before": current[1] if current else None})
        mlflow.log_params({
            "train_start": train.target_day.min(), "train_end": train.target_day.max(),
            "holdout_start": holdout.target_day.min(), "holdout_end": holdout.target_day.max(),
            "train_rows": len(train), "holdout_rows": len(holdout),
        })
        for operator, counts in raw.dropped.iterrows():
            mlflow.log_metrics({f"rows_dropped.{operator}.{rule}": n for rule, n in counts.items() if rule != "rows"})
        for column in [*forecasts, *YARDSTICKS]:
            mlflow.log_metrics({f"mape.{column.replace(' ', '_')}.{op}": v for op, v in scores[column].items()})
        mlflow.log_metric("gate.passed", int(decision.passed))
        mlflow.set_tags({"gate.passed": decision.passed, "gate.reason": decision.reason})
        mlflow.log_text(scores.to_csv(), "evaluation/holdout_mape.csv")
        if not decision.checks.empty:
            mlflow.log_text(decision.checks.to_csv(), "evaluation/gate_checks.csv")
        mlflow.log_text(raw.dropped.to_csv(), "validation/rows_dropped.csv")
        checks = pd.concat([raw.checks, feature_checks], ignore_index=True)
        mlflow.log_text(checks.to_csv(index=False), "validation/checks.csv")
        version = registry.register(candidate)
        registry.record_gate(client, version, decision.passed)
        promoted = decision.passed and (current is None or not await_approval)
        if promoted:
            registry.promote(client, version)
        mlflow.set_tags({"promoted": promoted, "awaiting_approval": decision.passed and not promoted})

    return Result(run_id=active.info.run_id, version=version, champion_before=current[1] if current else None,
                  decision=decision, promoted=promoted, scores=scores, dropped=raw.dropped,
                  checks=checks, data_docs=validator.data_docs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="add data/live, fetched by grid_forecast.refresh")
    parser.add_argument("--await-approval", action="store_true",
                        help="leave a candidate that passes the gate for a person to approve (grid_forecast.promote)")
    args = parser.parse_args(argv)
    result = run(live=args.live, await_approval=args.await_approval)
    print("Rows dropped by raw validation:")
    print(result.dropped.to_string())
    print("\nHoldout MAPE (%):")
    print(result.scores.round(2).to_string())
    if result.promoted:
        verdict = f"promoted: version {result.version} is now champion"
    elif result.decision.passed:
        verdict = (f"awaiting approval: version {result.champion_before} stays champion until a person approves "
                   f"version {result.version} (`python -m grid_forecast.promote {result.version}`)")
    else:
        verdict = f"not promoted: version {result.champion_before} stays champion"
    print(f"\nGate: {'passed' if result.decision.passed else 'failed'} ({result.decision.reason}); {verdict}.")
    print(f"MLflow run {result.run_id}. Data Docs: {result.data_docs}")


if __name__ == "__main__":
    main()
