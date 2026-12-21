"""What both pages read: the state folder, the prediction log and the data."""

from pathlib import Path

import pandas as pd
import streamlit as st

from grid_forecast import batch, data, pipeline

EMPTY_LOG = """The prediction log in `{state}` has no forecasts yet. To fill it on the snapshot, register a
champion and replay the daily job over the snapshot's last four weeks:

```bash
uv run python -m grid_forecast.pipeline
uv run python -m grid_forecast.batch --since 2026-11-02 --today 2026-11-29
```

Then reload this page."""


def state() -> Path:
    return pipeline.state_dir()


def log() -> pd.DataFrame:
    """Read fresh on every run, so a review shows at once."""
    return batch.read_log(state())


@st.cache_data(ttl="10m", show_spinner="Loading demand data")
def demand() -> pd.DataFrame:
    """The snapshot plus data/live: the actuals and the operator forecasts posted so far.
    Kept ten minutes, so a refresh shows up without restarting the app."""
    return data.load(live=True)[0]
