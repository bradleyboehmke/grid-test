"""The registry keeps every model and names the champion, wherever its state folder ends up."""

import shutil

import mlflow
import numpy as np

from grid_forecast import model, registry


def register_level0(state):
    client = registry.connect(state)
    with mlflow.start_run():
        version = registry.register(model.load(model.MODEL_FILE))
    return client, version


def test_there_is_no_champion_before_the_first_promotion(tmp_path):
    client, _ = register_level0(tmp_path / "state")
    assert registry.champion(client) is None


def test_the_promoted_version_is_champion(tmp_path):
    client, version = register_level0(tmp_path / "state")
    registry.promote(client, version)
    booster, champion_version = registry.champion(client)
    assert champion_version == version == "1"
    assert booster.feature_name() == model.load(model.MODEL_FILE).feature_name()


def test_a_moved_state_folder_still_serves_its_champion(tmp_path):
    # The live branch is written on a CI runner and read anywhere else; the container mounts it at /state.
    client, version = register_level0(tmp_path / "written_here")
    registry.promote(client, version)
    shutil.move(tmp_path / "written_here", tmp_path / "read_there")
    booster, champion_version = registry.champion(registry.connect(tmp_path / "read_there"))
    assert champion_version == "1"
    rows = np.zeros((1, booster.num_feature()))
    np.testing.assert_allclose(booster.predict(rows), model.load(model.MODEL_FILE).predict(rows))
