"""Check the data before it trains a model, with Great Expectations: raw data, then features.

Raw validation has two kinds of rules, both set in config/validation.yaml:

- Row rules decide about one operator's hour. A row that breaks one is dropped, so it
  never trains a model or feeds a lag. The rules run twice, as Great Expectations checks
  (so Data Docs report how many rows each caught) and as a filter, from the same config.
- Batch rules decide about a whole table. If one fails, validation raises
  ValidationFailed and the pipeline stops before training.

Feature validation has batch rules only. Every run writes its results to Data Docs, a
static website under gx/uncommitted/data_docs/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd
import yaml
from great_expectations.data_context.types.base import ProgressBarsConfig
from great_expectations.expectations.row_conditions import Column

from grid_forecast import config, data, features, open_meteo, snapshot

RATIO = "demand_to_operator_forecast"
RULES = ["demand_missing", "demand_implausible", "demand_off_operator_forecast"]


class ValidationFailed(Exception):
    """A batch rule failed: the data can't be trusted as a whole, so nothing trains on it."""


@dataclass(frozen=True)
class Rules:
    plausible_demand: dict[str, tuple[float, float]]
    demand_to_operator_forecast: dict[str, tuple[float, float]]
    batch: dict[str, dict]


def rules(path: Path = config.CONFIG_DIR / "validation.yaml") -> Rules:
    raw = yaml.safe_load(path.read_text())
    bounds = lambda d: {k: (v["min"], v["max"]) for k, v in (d or {}).items()}  # noqa: E731
    return Rules(
        plausible_demand=bounds(raw["row_rules"]["plausible_demand"]),
        demand_to_operator_forecast=bounds(raw["row_rules"]["demand_to_operator_forecast"]),
        batch=raw["batch_rules"],
    )


# --- Row rules as a filter -----------------------------------------------------------

def row_failures(hourly: pd.DataFrame, r: Rules) -> pd.DataFrame:
    """One column per row rule, True where the row breaks it; indexed like hourly.

    Matches the Great Expectations checks: a missing value is caught only by
    demand_missing, and an hour with no operator forecast isn't checked against it.
    """
    op, demand = hourly["operator"].astype(str), hourly["demand"]
    ratio = demand / hourly["operator_forecast"]
    out = pd.DataFrame(False, index=hourly.index, columns=RULES)
    out["demand_missing"] = demand.isna()
    for name, (lo, hi) in r.plausible_demand.items():
        mine = (op == name) & demand.notna()
        out.loc[mine, "demand_implausible"] = ~demand[mine].between(lo, hi)
    for name, (lo, hi) in r.demand_to_operator_forecast.items():
        mine = (op == name) & ratio.notna()
        out.loc[mine, "demand_off_operator_forecast"] = ~ratio[mine].between(lo, hi)
    return out


def dropped_counts(hourly: pd.DataFrame, failures: pd.DataFrame) -> pd.DataFrame:
    """Rows each rule caught, by operator, and the rows dropped (a row can break several)."""
    counts = failures.groupby(hourly["operator"].astype(str), sort=False).sum()
    counts["dropped"] = failures.any(axis=1).groupby(hourly["operator"].astype(str), sort=False).sum()
    counts["rows"] = hourly.groupby(hourly["operator"].astype(str), sort=False).size()
    return counts.rename_axis("operator").astype(int)


# --- Great Expectations ----------------------------------------------------------------

def _between(column: str, lo, hi, **kw) -> gxe.Expectation:
    return gxe.ExpectColumnValuesToBeBetween(column=column, min_value=lo, max_value=hi, **kw)


def _for_operator(name: str, rule: str) -> dict:
    """Arguments that limit a check to one operator's rows, and label it for summary()."""
    return {"row_condition": Column("operator") == name, "meta": {"rule": rule, "operator": name}}


def demand_batch_suite(r: Rules) -> gx.ExpectationSuite:
    names = [o.name for o in config.operators()]
    hours = r.batch["hour"]
    return gx.ExpectationSuite(name="raw_demand_batch", expectations=[
        gxe.ExpectTableColumnsToMatchSet(column_set=data.HOURLY_COLUMNS, exact_match=True),
        *[gxe.ExpectColumnValuesToNotBeNull(column=c) for c in ["operator", "target_day", "hour", "time_utc"]],
        gxe.ExpectColumnDistinctValuesToEqualSet(column="operator", value_set=names),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["operator", "time_utc"]),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["operator", "target_day", "hour"]),
        _between("hour", hours["min"], hours["max"]),
    ])


def weather_batch_suite(r: Rules) -> gx.ExpectationSuite:
    checks = []
    for v in open_meteo.VARIABLES:
        b = r.batch[v]
        checks += [gxe.ExpectColumnValuesToNotBeNull(column=v),
                   _between(v, b["min"], b["max"], **({"mostly": b["mostly"]} if "mostly" in b else {}))]
    return gx.ExpectationSuite(name="raw_weather_batch", expectations=[
        gxe.ExpectTableColumnsToMatchSet(column_set=["operator", "time_utc", *open_meteo.VARIABLES], exact_match=True),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["operator", "time_utc"]),
        *checks,
    ])


def demand_rows_suite(r: Rules) -> gx.ExpectationSuite:
    return gx.ExpectationSuite(name="raw_demand_rows", expectations=[
        gxe.ExpectColumnValuesToNotBeNull(column="demand", meta={"rule": "demand_missing"}),
        *[_between("demand", lo, hi, **_for_operator(name, "demand_implausible"))
          for name, (lo, hi) in r.plausible_demand.items()],
        *[_between(RATIO, lo, hi, **_for_operator(name, "demand_off_operator_forecast"))
          for name, (lo, hi) in r.demand_to_operator_forecast.items()],
    ])


def features_suite() -> gx.ExpectationSuite:
    columns = [*features.KEYS, *[f for f in features.FEATURES if f not in features.KEYS], "demand", "operator_forecast"]
    lags = [f for f in features.FEATURES if f.startswith(("demand_", "mean_demand_"))]
    calendar = ["day_of_week", "day_of_year", "holiday"]
    return gx.ExpectationSuite(name="features", expectations=[
        gxe.ExpectTableColumnsToMatchOrderedList(column_list=columns),
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["operator", "time_utc"]),
        # Training rows start when the archived weather forecasts do.
        gxe.ExpectColumnMinToBeBetween(column="time_utc", min_value=pd.Timestamp(snapshot.WEATHER_START, tz="UTC")),
        # Every row passed raw validation, so its demand is there and plausible.
        gxe.ExpectColumnValuesToNotBeNull(column="demand"),
        _between("demand", 0, None, strict_min=True),
        # Every target hour has its weather forecast and calendar.
        *[gxe.ExpectColumnValuesToNotBeNull(column=c) for c in [*open_meteo.VARIABLES, *calendar]],
        # Lags may be missing where an hour was dropped, but never zero or negative.
        *[_between(c, 0, None, strict_min=True) for c in lags],
    ])


@dataclass
class Validator:
    """A Great Expectations project in gx_dir, rebuilt from config/ on every run."""

    gx_dir: Path

    def __post_init__(self) -> None:
        self.context = gx.get_context(mode="file", project_root_dir=self.gx_dir)
        self.context.variables.progress_bars = ProgressBarsConfig(globally=False)
        self.context.variables.save()
        self.source = self.context.data_sources.add_or_update_pandas("pipeline")

    def run(self, checkpoint: str, batches: dict[str, tuple[gx.ExpectationSuite, pd.DataFrame]]) -> dict[str, gx.core.ExpectationSuiteValidationResult]:
        """Validate each frame against its suite, update Data Docs, and return results by suite name."""
        results = {}
        for name, (suite, frame) in batches.items():
            asset = next((a for a in self.source.assets if a.name == name), None) or self.source.add_dataframe_asset(name)
            batch_def = asset.batch_definitions[0] if asset.batch_definitions else asset.add_batch_definition_whole_dataframe("whole")
            suite = self.context.suites.add_or_update(suite)
            definition = self.context.validation_definitions.add_or_update(
                gx.ValidationDefinition(name=suite.name, data=batch_def, suite=suite))
            result = self.context.checkpoints.add_or_update(gx.Checkpoint(
                name=f"{checkpoint}_{name}", validation_definitions=[definition],
                actions=[gx.checkpoint.UpdateDataDocsAction(name="data_docs")],
            )).run(batch_parameters={"dataframe": frame})
            results[suite.name] = next(iter(result.run_results.values()))
        return results

    @property
    def data_docs(self) -> Path:
        return self.gx_dir / "gx" / "uncommitted" / "data_docs" / "local_site" / "index.html"


def summary(results: dict) -> pd.DataFrame:
    """One row per check: suite, what it checks, for which operator, whether it passed, rows caught."""
    rows = []
    for suite, result in results.items():
        for r in result.results:
            kw, meta = r.expectation_config.kwargs, r.expectation_config.meta or {}
            rows.append({
                "suite": suite,
                "check": r.expectation_config.type,
                "column": kw.get("column") or (", ".join(kw["column_list"]) if "compound" in r.expectation_config.type else None),
                "operator": meta.get("operator"),
                "passed": bool(r.success),
                "rows caught": r.result.get("unexpected_count"),
            })
    return pd.DataFrame(rows)


def _failed(results: dict) -> list[str]:
    return [f"{suite}: {r.expectation_config.type} {r.expectation_config.kwargs.get('column', '')}".rstrip()
            for suite, result in results.items() for r in result.results if not r.success]


# --- The two pipeline steps ------------------------------------------------------------

@dataclass
class RawResult:
    kept: pd.DataFrame       # the demand rows that passed every row rule
    dropped: pd.DataFrame    # rows each rule caught, by operator
    checks: pd.DataFrame     # every Great Expectations check and its result


def raw(hourly: pd.DataFrame, weather: pd.DataFrame, validator: Validator, r: Rules | None = None) -> RawResult:
    """Validate raw demand and weather; return the demand rows that may reach training.

    Raises ValidationFailed if a batch rule fails.
    """
    r = r or rules()
    with_ratio = hourly.assign(**{RATIO: hourly["demand"] / hourly["operator_forecast"]})
    results = validator.run("raw", {
        "demand": (demand_batch_suite(r), hourly),
        "weather": (weather_batch_suite(r), weather),
        "demand_rows": (demand_rows_suite(r), with_ratio),
    })
    checks = summary(results)
    batch_failures = _failed({k: v for k, v in results.items() if k != "raw_demand_rows"})
    if batch_failures:
        raise ValidationFailed("Raw data failed batch rules:\n  " + "\n  ".join(batch_failures))
    failures = row_failures(hourly, r)
    kept = hourly.loc[~failures.any(axis=1)].reset_index(drop=True)
    return RawResult(kept=kept, dropped=dropped_counts(hourly, failures), checks=checks)


def feature_table(table: pd.DataFrame, validator: Validator) -> pd.DataFrame:
    """Validate the feature table; return its checks. Raises ValidationFailed if one fails."""
    results = validator.run("features", {"features": (features_suite(), table)})
    failed = _failed(results)
    if failed:
        raise ValidationFailed("Features failed validation:\n  " + "\n  ".join(failed))
    return summary(results)

