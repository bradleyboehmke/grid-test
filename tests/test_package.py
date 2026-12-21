"""Placeholder test: the package installs and imports. Real tests arrive with the pipeline."""

import grid_forecast


def test_package_imports_with_a_version():
    assert grid_forecast.__version__


def test_package_imports_from_src_without_being_installed():
    # Colab installs requirements.txt only and imports grid_forecast from src/.
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [sys.executable, "-S", "-c", "import grid_forecast; print(grid_forecast.__version__)"],
        env={"PYTHONPATH": str(src)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
