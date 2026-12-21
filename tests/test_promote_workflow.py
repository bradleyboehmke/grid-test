"""A person approves a promotion by dispatching the promote workflow, which moves champion on the live branch."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def test_it_runs_only_when_a_person_dispatches_it_with_a_version():
    triggers = workflow("promote.yml")[True]  # YAML 1.1 reads the key `on` as True
    assert list(triggers) == ["workflow_dispatch"]
    assert triggers["workflow_dispatch"]["inputs"]["version"]["required"] is True


def test_copies_made_from_the_template_skip_it():
    job = workflow("promote.yml")["jobs"]["promote"]
    assert job["if"] == "github.repository == 'bradleyboehmke/grid-demand-forecasting'"


def test_it_promotes_on_the_live_branch_and_never_touches_main():
    job = workflow("promote.yml")["jobs"]["promote"]
    assert job["env"]["GRID_FORECAST_STATE"].endswith("/live")
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert "grid_forecast.promote" in script and "git push origin live" in script
    assert "push origin main" not in script


def test_it_never_runs_at_the_same_time_as_the_daily_job():
    assert workflow("promote.yml")["concurrency"]["group"] == workflow("daily.yml")["concurrency"]["group"]
