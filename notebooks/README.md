# Notebooks

Notebooks 1 to 4 are level 0 of the system: a person runs them in order. Notebooks 5 and 6 are level 1: the training pipeline, then the daily batch job that serves and monitors. Each one loads the data again, so any of them also runs on its own.

| Notebook | |
|---|---|
| 1. Ingest the snapshot | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/01_ingest.ipynb) |
| 2. Explore | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/02_explore.ipynb) |
| 3. Train | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/03_train.ipynb) |
| 4. Evaluate | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/04_evaluate.ipynb) |
| 5. Run the pipeline (level 1) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/05_pipeline.ipynb) |
| 6. Serve and monitor (level 1) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bradleyboehmke/grid-demand-forecasting/blob/main/notebooks/06_serve_and_monitor.ipynb) |

The first cell of each sets up the run. In Colab it clones the repository into `/content/grid-demand-forecasting` and installs `requirements-colab.txt`: only our direct dependencies, so pip leaves Colab's own versions of everything else alone ([ADR 0002](../docs/adr/0002-colab-installs-direct-pins-only.md)). Elsewhere it uses the checkout you're in.

Each notebook's Colab badge opens this repository's `main`. Two consequences:

- **A copy made from the template** still opens the original's notebooks from its badges. Change `REPO` in the setup cell, and the links, to your copy.
- **A tagged level**, such as `level-0-manual`, also opens `main` from its badges. To run the code as it was at the tag, set `REF` to the tag in the setup cell.

The notebooks import their code from `src/grid_forecast/`, so they stay short and training and serving share one definition of the features. They're committed without outputs; `tests/test_notebooks.py` runs each one top to bottom.
