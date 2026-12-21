"""Level 2's Streamlit app: the monitoring page and the review queue, driven as a person would."""

from datetime import date
from pathlib import Path

import mlflow
import pytest
from streamlit.testing.v1 import AppTest

from grid_forecast import batch, data, model, registry, review

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(scope="module")
def replayed(tmp_path_factory):
    """Two weeks of the daily job on the snapshot: days through 11-28 scored, 11-29 and 11-30 open."""
    state = tmp_path_factory.mktemp("state")
    client = registry.connect(state)
    with mlflow.start_run():
        registry.promote(client, registry.register(model.load(model.MODEL_FILE)))
    batch.backfill(date(2026, 11, 16), date(2026, 11, 29), state=state, loaded=data.load(), reports=False)
    return state


@pytest.fixture
def state(replayed, tmp_path, monkeypatch):
    """A copy of the replayed prediction log, so a test's reviews don't reach the next test."""
    (tmp_path / "predictions").mkdir()
    batch.write_log(batch.read_log(replayed), tmp_path)
    monkeypatch.setenv("GRID_FORECAST_STATE", str(tmp_path))
    return tmp_path


def _run(page: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page:
        at.switch_page(page).run()
    assert not at.exception, at.exception
    return at


def test_the_monitoring_page_shows_errors_by_operator_against_the_yardsticks(state):
    at = _run()
    table = at.dataframe[0].value
    assert table.index.tolist() == ["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"]
    assert {"model forecast", "served forecast", "naive forecast", "operator forecast"} <= set(table.columns)
    assert len(at.get("plotly_chart")) >= 1


def test_the_monitoring_page_says_how_to_fill_an_empty_log(tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_FORECAST_STATE", str(tmp_path))
    at = _run()
    assert "grid_forecast.batch" in at.info[0].value


def test_the_review_queue_lists_the_flagged_operator_days(state):
    at = _run("review_queue.py")
    queued = review.queue(batch.read_log(state), data.load(live=True)[0], review.read_reviews(state),
                          review.settings()["threshold"])
    assert not queued.empty and "PSCO" in set(queued["operator"])
    shown = at.dataframe[0].value
    assert len(shown) == len(queued)
    assert at.selectbox[0].options[0].startswith(f"{queued['operator'][0]}, {queued['target_day'][0]}")


def test_override_from_the_queue_is_logged_and_changes_the_served_forecast(state):
    at = _run("review_queue.py")
    operator, target_day = at.selectbox[0].value.split(", ")[:2]
    at.text_input[0].input("Brad")
    at.button(key="override").click().run()
    assert not at.exception, at.exception
    reviews = review.read_reviews(state)
    assert reviews[["operator", "decision", "reviewer"]].values.tolist() == [[operator, "override", "Brad"]]
    log = batch.read_log(state)
    day = log.loc[(log["operator"] == operator) & (log["target_day"] == date.fromisoformat(target_day))]
    assert not day["served_forecast"].equals(day["model_forecast"])
    assert (operator, date.fromisoformat(target_day)) not in set(
        zip(*[review.queue(log, data.load(live=True)[0], reviews, review.settings()["threshold"])[c]
              for c in ("operator", "target_day")]))


def test_accept_from_the_queue_is_logged_and_leaves_the_served_forecast(state):
    at = _run("review_queue.py")
    at.button(key="accept").click().run()
    assert not at.exception, at.exception
    assert review.read_reviews(state)["decision"].tolist() == ["accept"]
    log = batch.read_log(state)
    assert log["served_forecast"].equals(log["model_forecast"])


def test_the_monitoring_page_works_with_one_scored_day(replayed, tmp_path, monkeypatch):
    log = batch.read_log(replayed)
    batch.write_log(log.loc[log["target_day"] == date(2026, 11, 17)], tmp_path)
    monkeypatch.setenv("GRID_FORECAST_STATE", str(tmp_path))
    at = _run()
    assert at.dataframe[0].value["days"].max() == 1
