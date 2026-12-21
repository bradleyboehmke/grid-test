# The FastAPI service (grid_forecast.api) in a container.
#
#   docker build -t grid-forecast .
#   docker run --rm -p 8000:8000 -v "$PWD:/state" grid-forecast
#
# The image holds the code, config/ and the snapshot. The model comes from outside: mount
# a state folder at /state that holds a registry with a champion (mlflow.db and
# mlartifacts/), such as the repository after `python -m grid_forecast.pipeline`, or a
# checkout of the `live` branch. Mount data/live at /app/data/live to serve days after
# the snapshot. Then open http://localhost:8000/docs.

FROM python:3.13-slim

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.11.32  # the devcontainer's and CI's uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    GRID_FORECAST_STATE=/state \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=true \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# Dependencies first, from the lock, so code changes don't reinstall them
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src/ src/
COPY config/ config/
COPY data/snapshot/ data/snapshot/
RUN uv sync --frozen --no-dev  # installs the project editable, so config/ and data/ resolve under /app

EXPOSE 8000
CMD ["uvicorn", "grid_forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
