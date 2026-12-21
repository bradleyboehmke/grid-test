"""Score forecasts against actuals (MAPE by operator), and the promotion gate built on it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from grid_forecast import config


def percentage_errors(rows: pd.DataFrame, forecasts: list[str], actual: str = "demand") -> pd.DataFrame:
    """Absolute percentage error of each forecast column, for the hours every forecast can be scored on:
    actuals above zero and a value from every forecast. Zero or missing actuals can't be scored as a
    percentage. Indexed like rows."""
    scored = rows.loc[(rows[actual] > 0) & rows[forecasts].notna().all(axis=1)]
    return scored[forecasts].sub(scored[actual], axis=0).abs().div(scored[actual], axis=0) * 100


def mape_by_operator(rows: pd.DataFrame, forecasts: list[str], actual: str = "demand") -> pd.DataFrame:
    """MAPE in percent for each forecast column, one row per operator, plus the hours scored.

    Every forecast is scored on the same hours (percentage_errors).
    """
    errors = percentage_errors(rows, forecasts, actual)
    errors["operator"] = rows.loc[errors.index, "operator"]
    grouped = errors.groupby("operator", observed=True, sort=False)
    out = grouped[forecasts].mean()
    out["hours"] = grouped.size()
    order = rows["operator"].cat.categories if isinstance(rows["operator"].dtype, pd.CategoricalDtype) else pd.unique(rows["operator"])
    return out.reindex([o for o in order if o in out.index])


GATE_FILE = config.CONFIG_DIR / "gate.yaml"


def gate_settings(path: Path = GATE_FILE) -> dict:
    return yaml.safe_load(path.read_text())


@dataclass(frozen=True)
class Decision:
    passed: bool
    reason: str
    checks: pd.DataFrame  # one row per gated operator: champion, candidate, limit, within limit


def gate(candidate: pd.Series, champion: pd.Series | None, gated: list[str], max_worse_relative: float) -> Decision:
    """The promotion gate: does the candidate beat the champion over the holdout?

    candidate and champion are MAPE by operator, scored on the same hours. Only gated
    operators count. The candidate passes if its MAPE averaged over them is lower than
    the champion's, and no gated operator's MAPE is more than max_worse_relative worse.
    With no champion yet, it passes.
    """
    if champion is None:
        return Decision(True, "no champion yet", pd.DataFrame())
    checks = pd.DataFrame({"champion": champion.reindex(gated), "candidate": candidate.reindex(gated)})
    checks["limit"] = checks["champion"] * (1 + max_worse_relative)
    checks["within limit"] = checks["candidate"] <= checks["limit"]
    mean_candidate, mean_champion = checks["candidate"].mean(), checks["champion"].mean()
    worse = list(checks.index[~checks["within limit"]])
    if mean_candidate >= mean_champion:
        return Decision(False, f"mean MAPE {mean_candidate:.3f}% doesn't beat the champion's {mean_champion:.3f}%", checks)
    if worse:
        return Decision(False, f"more than {max_worse_relative:.0%} worse than the champion for {', '.join(worse)}", checks)
    return Decision(True, f"mean MAPE {mean_candidate:.3f}% beats the champion's {mean_champion:.3f}%, "
                          f"and no gated operator is more than {max_worse_relative:.0%} worse", checks)
