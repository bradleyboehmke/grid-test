#!/usr/bin/env bash
# Serve level 2's three UIs on the snapshot: the MLflow UI (5000), the API (8000) and the
# Streamlit app (8501). In a Codespace all three ports are forwarded.
#
#   bash scripts/serve_all.sh
#
# First it registers a champion if the state folder has no registry, and fills the
# prediction log if it is empty, by replaying the daily job over the snapshot's last four
# weeks. The state folder is the repository, or GRID_FORECAST_STATE. Ctrl-C stops all three.
set -euo pipefail
cd "$(dirname "$0")/.."
state="${GRID_FORECAST_STATE:-$PWD}"
# A Codespace forwards ports only from 0.0.0.0 (checked in #5); elsewhere stay on this machine.
host=$([ -n "${CODESPACES:-}" ] && echo 0.0.0.0 || echo 127.0.0.1)

if [ ! -f "$state/mlflow.db" ]; then
  uv run python -m grid_forecast.pipeline
fi
if [ ! -f "$state/predictions/prediction_log.parquet" ]; then
  uv run python -m grid_forecast.batch --since 2026-11-02 --today 2026-11-29 > /dev/null
fi

trap 'kill 0' EXIT
uv run mlflow ui --backend-store-uri "sqlite:///$state/mlflow.db" --host "$host" --port 5000 &
uv run uvicorn grid_forecast.api:app --host "$host" --port 8000 &
uv run streamlit run app/streamlit_app.py --server.port 8501 --server.address "$host" --server.headless true &
echo "MLflow UI: http://127.0.0.1:5000   API: http://127.0.0.1:8000/docs   App: http://127.0.0.1:8501"
wait
