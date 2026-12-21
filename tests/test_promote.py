"""From level 2, a person approves each promotion: only an approved candidate that passed the gate becomes champion."""

from datetime import datetime, timezone

import mlflow
import pytest

from grid_forecast import model, promote, registry


def register(state, gate_passed: bool) -> str:
    """A candidate in state's registry, with the promotion gate's decision on it."""
    client = registry.connect(state)
    with mlflow.start_run():
        version = registry.register(model.load(model.MODEL_FILE))
    registry.record_gate(client, version, gate_passed)
    return version


def champion_version(state) -> str | None:
    return registry.champion_version(registry.connect(state))


def test_an_approved_candidate_that_passed_the_gate_becomes_champion(tmp_path):
    first, second = register(tmp_path, gate_passed=True), register(tmp_path, gate_passed=True)
    promote.approve(tmp_path, first, approver="someone")
    promote.approve(tmp_path, second, approver="Brad")
    assert champion_version(tmp_path) == second


def test_a_candidate_that_failed_the_gate_cant_be_approved(tmp_path):
    passed, failed = register(tmp_path, gate_passed=True), register(tmp_path, gate_passed=False)
    promote.approve(tmp_path, passed)
    with pytest.raises(ValueError, match="failed the promotion gate"):
        promote.approve(tmp_path, failed)
    assert champion_version(tmp_path) == passed


def test_a_version_that_isnt_in_the_registry_cant_be_approved(tmp_path):
    register(tmp_path, gate_passed=True)
    with pytest.raises(ValueError, match="Version 7 is not in the registry"):
        promote.approve(tmp_path, "7")
    assert champion_version(tmp_path) is None


def test_each_approval_records_who_approved_it_when_and_what_it_replaced(tmp_path):
    first, second = register(tmp_path, gate_passed=True), register(tmp_path, gate_passed=True)
    promote.approve(tmp_path, first, approver="someone", now=datetime(2027, 1, 4, 19, tzinfo=timezone.utc))
    promote.approve(tmp_path, second, approver="Brad", now=datetime(2027, 1, 11, 19, tzinfo=timezone.utc))
    log = promote.read_approvals(tmp_path)
    assert log.to_dict("records") == [
        {"version": "1", "replaced": None, "approver": "someone", "approved_at": "2027-01-04T19:00:00+00:00"},
        {"version": "2", "replaced": "1", "approver": "Brad", "approved_at": "2027-01-11T19:00:00+00:00"},
    ]


def test_the_champion_cant_be_approved_again(tmp_path):
    version = register(tmp_path, gate_passed=True)
    promote.approve(tmp_path, version)
    with pytest.raises(ValueError, match="Version 1 is already champion"):
        promote.approve(tmp_path, version)
    assert len(promote.read_approvals(tmp_path)) == 1


def test_a_version_is_named_by_its_number(tmp_path):
    register(tmp_path, gate_passed=True)
    promote.approve(tmp_path, "01")
    with pytest.raises(ValueError, match="Version 1 is already champion"):
        promote.approve(tmp_path, " 1")
    with pytest.raises(ValueError, match="'latest' is not a registry version number"):
        promote.approve(tmp_path, "latest")
    assert promote.read_approvals(tmp_path)["version"].tolist() == ["1"]
