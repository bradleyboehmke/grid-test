"""Colab installs only the direct dependencies, pinned as pyproject.toml pins them (docs/adr/0002)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pins(path):
    lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
    return [line for line in lines if line]


def test_colab_requirements_are_exactly_the_direct_dependencies():
    direct = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
    assert pins(ROOT / "requirements-colab.txt") == direct


def test_every_notebook_installs_the_colab_requirements():
    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        text = nb.read_text()
        assert "-r requirements-colab.txt" in text, nb.name
        assert "colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/" + nb.name in text, nb.name
