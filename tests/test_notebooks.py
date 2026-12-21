"""The notebooks run top to bottom, as a person would run them."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


def test_there_are_four_level_0_notebooks_and_two_level_1():
    assert [p.name for p in NOTEBOOKS] == ["01_ingest.ipynb", "02_explore.ipynb", "03_train.ipynb", "04_evaluate.ipynb",
                                           "05_pipeline.ipynb", "06_serve_and_monitor.ipynb"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs_top_to_bottom(path, tmp_path, monkeypatch):
    monkeypatch.setenv("GRID_FORECAST_STATE", str(tmp_path))  # a fresh registry and prediction log for each notebook
    book = nbformat.read(path, as_version=4)
    NotebookClient(book, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_committed_without_outputs(path):
    book = nbformat.read(path, as_version=4)
    assert all(not c.get("outputs") and not c.get("execution_count") for c in book.cells if c.cell_type == "code")
