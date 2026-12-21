"""CI runs the tests and checks the container on every pull request and every push to main."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def workflow() -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())


def test_it_runs_on_pull_requests_and_main():
    triggers = workflow()[True]  # YAML 1.1 reads the key `on` as True
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]


def test_it_runs_the_tests():
    script = "\n".join(step.get("run", "") for step in workflow()["jobs"]["test"]["steps"])
    assert "uv run pytest" in script


def test_it_builds_the_container_and_asks_it_for_a_forecast():
    script = "\n".join(step.get("run", "") for step in workflow()["jobs"]["container"]["steps"])
    assert "docker build" in script and "docker run" in script and "/forecast" in script


def test_the_container_serves_the_api():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert 'CMD ["uvicorn", "grid_forecast.api:app"' in dockerfile
    assert "GRID_FORECAST_STATE=/state" in dockerfile
