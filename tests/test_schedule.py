"""The daily workflow runs at the issue time, upstream only, and writes to the live branch, never main."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily.yml"


def workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def test_it_runs_daily_at_18_utc_and_by_hand():
    triggers = workflow()[True]  # YAML 1.1 reads the key `on` as True
    assert triggers["schedule"] == [{"cron": "0 18 * * *"}]
    assert "workflow_dispatch" in triggers


def test_copies_made_from_the_template_skip_it():
    job = workflow()["jobs"]["daily"]
    assert job["if"] == "github.repository == 'bradleyboehmke/grid-demand-forecasting'"


def test_it_keeps_state_in_the_live_branch_and_runs_the_daily_job():
    job = workflow()["jobs"]["daily"]
    assert job["env"]["GRID_FORECAST_STATE"].endswith("/live")
    script = "\n".join(step.get("run", "") for step in job["steps"])
    for command in ["grid_forecast.refresh", "grid_forecast.pipeline --live --await-approval",
                    "grid_forecast.batch --live",
                    "git push origin live"]:
        assert command in script
    assert "push origin main" not in script
