# Colab installs only the direct dependencies, not the whole lock

Colab's install cell was to install `requirements.txt`, the whole of `uv.lock` exported, so Colab and the devcontainer would run identical versions of everything. In Colab that replaced Colab's own versions of indirect dependencies its preinstalled packages rely on: `python-dateutil` 4.0.0 where BigQuery, bigframes and others need below 3, `google-auth` 2.63.6 where `google-colab` pins 2.63.1, and newer `opentelemetry` and `protobuf`. pip printed about fifteen conflict warnings on the first run of every notebook. Nothing we use broke, but students would read the red as a failure. None of our direct dependencies needs those newer versions, so Colab now installs `requirements-colab.txt`: the direct dependencies, pinned exactly as in `pyproject.toml`. pip keeps any version Colab already has that satisfies them.

The cost is that Colab's indirect versions can differ from the lock's. The direct pins, which decide our code's behaviour, still match the lock everywhere. Codespaces, the devcontainer and CI still install the lock exactly. A test keeps `requirements-colab.txt` equal to `pyproject.toml`'s dependencies.

## Considered options

- **Install the whole lock (the earlier decision):** rejected, for the conflicts above in every student's first run.
- **Keep the whole lock and explain the warnings in the setup cell:** rejected. It's honest but noisy, and it teaches students to ignore red output.
- **Install nothing at level 0, since Colab already has most of what level 0 uses:** rejected. Level 1 needs MLflow and Great Expectations, and one install cell across levels is simpler.
