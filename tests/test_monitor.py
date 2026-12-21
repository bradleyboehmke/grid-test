"""Monitoring: scores of the logged forecasts once actuals arrive, and Evidently drift and performance reports."""

from datetime import date

import mlflow
import pytest

from grid_forecast import batch, data, model, monitor, registry


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Two weeks of the daily job on the snapshot, reports written on the last day."""
    state = tmp_path_factory.mktemp("state")
    client = registry.connect(state)
    with mlflow.start_run():
        registry.promote(client, registry.register(model.load(model.MODEL_FILE)))
    loaded = data.load()
    results = batch.backfill(date(2026, 11, 16), date(2026, 11, 29), state=state, loaded=loaded)
    return state, results, batch.read_log(state)


def test_backfill_runs_the_daily_job_for_each_day(run):
    _, results, log = run
    assert len(results) == 14
    assert log["target_day"].min() == date(2026, 11, 17) and log["target_day"].max() == date(2026, 11, 30)


def test_performance_scores_model_served_and_yardsticks_by_operator(run):
    _, _, log = run
    scores = monitor.performance(log, today=date(2026, 11, 29), window_days=14)
    assert scores.index.tolist() == ["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"]
    assert list(scores.columns[:4]) == ["model forecast", "served forecast", "naive forecast", "operator forecast"]
    assert scores["model forecast"].equals(scores["served forecast"])
    assert scores.loc["PSCO", "model forecast"] < scores.loc["PSCO", "operator forecast"]
    assert scores["days"].max() == 12  # 11-17 to 11-28: on 11-29 that day isn't over yet


def test_performance_counts_only_the_window(run):
    _, _, log = run
    assert monitor.performance(log, today=date(2026, 11, 29), window_days=3)["days"].max() == 3


def test_the_last_run_writes_drift_and_performance_reports_as_html(run):
    state, results, _ = run
    last = results[-1]
    assert last.reports == {"drift": state / "reports" / "drift.html", "performance": state / "reports" / "performance.html"}
    for path in last.reports.values():
        assert path.read_text().lstrip().lower().startswith("<html") or "<html" in path.read_text()[:500].lower()
    assert all(r.reports == {} for r in results[:-1])


def test_the_reports_display_in_a_notebook(run):
    state, _, log = run
    drift = monitor.drift_report(log, *data.load(), today=date(2026, 11, 29), window_days=14)
    performance = monitor.performance_report(log, today=date(2026, 11, 29), window_days=14)
    assert "<" in drift._repr_html_() and "<" in performance._repr_html_()


def test_daily_errors_score_each_target_day_by_operator_for_every_forecast(run):
    _, _, log = run
    daily = monitor.daily_errors(log)
    assert list(daily.columns) == ["operator", "target_day", "forecast", "mape", "hours"]
    assert set(daily["forecast"]) == set(monitor.FORECASTS)
    assert daily["target_day"].min() == date(2026, 11, 17) and daily["target_day"].max() == date(2026, 11, 28)
    one = daily.loc[(daily["operator"] == "ERCOT") & (daily["target_day"] == date(2026, 11, 20))]
    assert len(one) == 4 and one["hours"].eq(24).all() and one["mape"].between(0, 50).all()
    # Over the window, the daily errors average to performance's MAPE when every day has the same hours.
    window = monitor.performance(log, today=date(2026, 11, 29), window_days=14)
    ercot = daily.loc[(daily["operator"] == "ERCOT") & (daily["forecast"] == "model forecast")]
    assert (ercot["mape"] * ercot["hours"]).sum() / ercot["hours"].sum() == \
        pytest.approx(window.loc["ERCOT", "model forecast"])
