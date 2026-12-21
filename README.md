# Grid demand forecasting

Each day at the issue time, this system forecasts every target hour of the next target day's electricity demand for six U.S. grid operators. Once the actuals arrive, it scores each forecast against them and against the operator forecast. It is the reference system for the [Designing ML Systems path](https://github.com/bradleyboehmke/ds-ai-field-guide) and BANA 7075. Terms like *operator*, *issue time* and *champion* are defined in [`GLOSSARY.md`](GLOSSARY.md).

> **Status: level 1.** Level 0 is tagged `level-0-manual` and level 1 `level-1-pipeline`. Level 2 is under way: tests, CI, the API and its container, the monitoring and review app, and approved promotion are in ([#1](https://github.com/bradleyboehmke/grid-demand-forecasting/issues/1)).

## Maturity levels

The system is built in the order of Google's MLOps maturity levels, and each level is tagged:

| Tag | What it is |
|---|---|
| `level-0-manual` | Notebooks. A person trains the model and hands the file to a serving script. |
| `level-1-pipeline` | An automated pipeline that runs on a schedule, with validation, a registry and monitoring. |
| `main` (level 2) | Tests and CI/CD, a container, an API and an app. Retraining produces candidates, and a person approves each promotion. |

## Level 0: manual

A person runs four notebooks in order, saves the model file, and hands it to serving, which loads it and forecasts. Nothing is scheduled, validated, tracked or gated. Each later level fixes one of those.

| Step | Where | What it does |
|---|---|---|
| Ingest | [`notebooks/01_ingest.ipynb`](notebooks/01_ingest.ipynb) | Reads the snapshot, shows the raw mess, and builds one tidy table keyed by operator and UTC hour |
| Explore | [`notebooks/02_explore.ipynb`](notebooks/02_explore.ipynb) | Demand over time, temperature against demand, and how good each operator forecast is |
| Train | [`notebooks/03_train.ipynb`](notebooks/03_train.ipynb) | Trains one LightGBM model for all operators with the fixed settings in [`config/model.yaml`](config/model.yaml), explains it with SHAP, and saves `models/level0_lightgbm.txt` |
| Evaluate | [`notebooks/04_evaluate.ipynb`](notebooks/04_evaluate.ipynb) | Scores the saved model on the snapshot's last six weeks against the naive forecast and each operator forecast |
| Serve | The last step of [`notebooks/04_evaluate.ipynb`](notebooks/04_evaluate.ipynb) | Hands the saved model file to serving, which forecasts every target hour of one target day |

**The forecast.** At the issue time, 13:00 US Eastern, forecast every target hour of the next target day in each operator's local time. The features use demand from 48 hours or more before each target hour (including the same local hour a week earlier, the naive forecast), the weather forecast made 48 hours before it, and the calendar ([`src/grid_forecast/features.py`](src/grid_forecast/features.py)). Training and serving build features with the same code.

**Holdout MAPE (%)**, 2026-10-20 to 2026-11-30, from the snapshot alone, every forecast scored on the same hours:

| Operator | Model forecast | Naive forecast | Operator forecast |
|---|---|---|---|
| ERCOT | 3.3 | 7.0 | 1.1 |
| PJM | 3.3 | 4.2 | 3.0 |
| PSCO | 5.7 | 7.2 | 22.0 |
| NEVP | 3.9 | 4.8 | 17.8 |
| CAISO | 3.6 | 5.7 | 9.3 |
| SRP | 30.0 | 32.0 | 32.7 |

The model beats the naive forecast everywhere, and beats the operator forecasts of PSCO, NEVP and CAISO. It doesn't beat ERCOT's or PJM's. Everything misses SRP, whose reported demand stopped matching its forecast in 2026.

**Serving.** At level 0, serving was a script, `scripts/serve.py`, that loaded whatever file was in `models/`. It survives in the `level-0-manual` tag. On `main`, level 1's daily batch job does the serving, and notebook 4's last step hands it the level-0 model file.

**What level 0 leaves to a person:** checking the data before training, recording which data and settings made the model file, deciding whether it is good enough to replace the last one, and running everything each day.

## Level 1: pipeline

Level 1 has two halves: a training pipeline that ends in a gated model registry, and a daily batch job that forecasts with the registry's champion and monitors its forecasts. A schedule runs both.

### Training pipeline

One command runs the training pipeline, from the snapshot to a registered, gated model:

```bash
uv run python -m grid_forecast.pipeline
```

In Colab, [`notebooks/05_pipeline.ipynb`](notebooks/05_pipeline.ipynb) runs it and walks through what each step found. Add `--live` to train on the refreshed data in `data/live/` too.

| Step | Code | What it does |
|---|---|---|
| Ingest | [`data.py`](src/grid_forecast/data.py) | Reads the snapshot |
| Validate raw | [`validation.py`](src/grid_forecast/validation.py) | Checks demand and weather with Great Expectations. Drops the demand hours that break a row rule and stops the run if a batch rule fails ([`config/validation.yaml`](config/validation.yaml)) |
| Build features | [`features.py`](src/grid_forecast/features.py) | The same features as level 0 |
| Validate features | [`validation.py`](src/grid_forecast/validation.py) | Checks the feature table, and stops the run if a check fails |
| Train | [`model.py`](src/grid_forecast/model.py) | Trains a candidate on everything before the last six weeks |
| Evaluate | [`evaluate.py`](src/grid_forecast/evaluate.py) | Scores the candidate and the champion on the last six weeks, with the naive and operator forecasts beside them, and applies the promotion gate ([`config/gate.yaml`](config/gate.yaml)) |
| Register | [`registry.py`](src/grid_forecast/registry.py) | Logs the run to MLflow and adds the candidate to the registry. If it passed the gate, the `champion` alias moves to it |

**Raw validation.** Row rules judge one operator's hour: demand must be reported and inside the operator's plausible range, and for SRP alone it must be within 30% of SRP's own forecast. An hour that breaks one is dropped before features are built, so it never trains a model or feeds a lag. On the snapshot they drop missing hours for every operator, NEVP's zeros and ten-times spikes, PSCO's negative hours, and about 740 SRP hours from 2026 where demand and forecast disagree. The forecast check is off for PSCO on purpose: PSCO's forecast is the broken number there, not its demand. Batch rules judge a whole table (columns, one row per operator and hour, hours 1 to 25, weather in range), and a failure stops the run. Every run writes Great Expectations' Data Docs, a small website of the results, to `gx/uncommitted/data_docs/local_site/index.html`.

**The promotion gate.** Over the last six weeks, the candidate's MAPE averaged over the gated operators must be lower than the champion's, and no gated operator's MAPE may be more than 10% worse than the champion's (3.0% may rise to 3.3%, no further). The limit is relative so that it treats ERCOT's 3% and PSCO's 6% alike. At level 1 a candidate that passes becomes champion at once, and the first candidate becomes champion because there is none to beat. Level 2's scheduled retraining adds a person's approval ([below](#retraining-and-approved-promotion)).

**Where it keeps its state.** `mlflow.db` (runs and the registry), `mlartifacts/` (models and logged files) and `gx/` (Great Expectations and Data Docs) are written in the repository and not committed. Set `GRID_FORECAST_STATE` to keep them somewhere else. To browse runs and model versions:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Daily batch job: serve and monitor

At the issue time each day, one command forecasts tomorrow and checks on the forecasts before it:

```bash
uv run python -m grid_forecast.batch --live
```

In Colab, [`notebooks/06_serve_and_monitor.ipynb`](notebooks/06_serve_and_monitor.ipynb) replays it on the snapshot's last two weeks and shows what it logged and reported. To run it once on the snapshot alone, as the issue time on 2026-11-29 saw it, which forecasts the snapshot's last day:

```bash
uv run python -m grid_forecast.batch --today 2026-11-29
```

| Step | Code | What it does |
|---|---|---|
| Score | [`batch.py`](src/grid_forecast/batch.py) | Fills in the actuals and the operator forecast for every logged hour whose target day is over. An hour is scored once, against demand as first reported; later revisions don't rescore it |
| Forecast | [`batch.py`](src/grid_forecast/batch.py) | Forecasts every target hour of tomorrow with the registry's `champion`, using the same features as training. A target day is forecast once; a second run leaves it alone |
| Log | [`batch.py`](src/grid_forecast/batch.py) | Adds the forecast to the prediction log, `predictions/prediction_log.parquet`: the model forecast, the served forecast, the naive forecast, the champion's version and the issue date |
| Monitor | [`monitor.py`](src/grid_forecast/monitor.py) | Writes two Evidently reports to `reports/`: `performance.html` scores the last two weeks' forecasts, and `drift.html` compares the model's weather and lagged-demand inputs with a fixed reference, the snapshot's holdout ([`config/monitoring.yaml`](config/monitoring.yaml)) |

**Model and served forecasts.** The log keeps both. The served forecast is the one the system stands behind: the model forecast, unless a review overrides it with the operator forecast. Level 1 has no reviews, so the two are equal; level 2's review queue makes them differ, and because both are scored, the log shows whether reviews helped.

**Scores come from raw actuals.** Monitoring scores what was reported, without raw validation. SRP's reported demand swings far from its own forecast in late 2026, so the model's SRP scores look bad here while the holdout's looked fine. Notebook 6 walks through it.

The job reads the champion from the registry, so run the training pipeline first. For a day after the snapshot, run the refresh first and pass `--live`. The log and reports go in the same state folder as `mlflow.db`.

### The schedule and the `live` branch

[`.github/workflows/daily.yml`](.github/workflows/daily.yml) runs every day at 18:00 UTC, which is the 13:00 Eastern issue time in winter and an hour later in summer. It refreshes the data, runs the training pipeline with `--live --await-approval` on Mondays (or when there is no registry yet), runs the batch job, and commits the results to an orphan branch, `live`: the refreshed `data/live/`, the prediction log, `mlflow.db`, every candidate in `mlartifacts/`, and the latest reports. `main` never changes, so its snapshot stays fixed and lessons reproduce. The daily commits also keep GitHub from turning the schedule off after 60 days without activity.

Only this repository runs the schedule: the job is guarded by `if: github.repository == 'bradleyboehmke/grid-demand-forecasting'`. A copy made from the template skips it until you change that line to your copy's name.

**What level 1 leaves to a person:** reading the reports and acting on them, and deciding whether a day's forecast looks wrong. The gate promotes a Monday candidate on its own; nobody approves it. Level 2 adds a review queue, a monitoring app, tests and a container, and a person's approval for each promotion.

## Level 2: tests, CI, a container and an API

Level 2 is being built ([#1](https://github.com/bradleyboehmke/grid-demand-forecasting/issues/1)). So far it has a test suite that CI runs, an API that forecasts on request, a container for it, an app for monitoring and reviewing forecasts, and retraining whose candidates a person approves.

### Tests and CI

`uv run pytest` runs the tests in `tests/`, which cover each module in `src/grid_forecast/`, the notebooks, the config and the workflows. [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every pull request and every push to `main`. Its `test` job installs from the lock, checks that `requirements.txt` matches it, and runs the tests. Its `container` job builds the image, starts it with the level-0 model registered as champion, and asks it for a forecast.

### The API

[`api.py`](src/grid_forecast/api.py) serves the champion's model forecast for one operator's target hour. Start it, then open `/docs` (in a Codespace, port 8000 is forwarded):

```bash
uv run uvicorn grid_forecast.api:app --port 8000
```

A request names an operator, a target day and a target hour, and nothing else; anything more is refused with a 422. The service builds the features itself, with the same code as training and the daily batch job, from the snapshot plus `data/live/`:

```bash
curl -X POST localhost:8000/forecast -H 'content-type: application/json' \
  -d '{"operator": "ERCOT", "target_day": "2026-11-30", "hour": 18}'
```

The answer carries the model forecast and the naive forecast in MW, the hour's end in UTC, and the champion's version. Hour 25 exists only on the day daylight saving time ends. A target day whose weather forecast or recent demand isn't on hand gets a 404 that says to run the refresh. The service loads the champion when it starts, from the same state folder as the pipeline, so run the training pipeline first. It keeps the champion and the data it loaded until it restarts, so restart it after a promotion or a refresh. Its answers aren't written to the prediction log: the daily job's forecast is the one the system stands behind. `GET /health` names the champion's version.

In a notebook, `fastapi.testclient.TestClient(api.app)` calls the API with no server.

### The container

The [`Dockerfile`](Dockerfile) packages the API with the code, `config/` and the snapshot. The model isn't in the image: mount a state folder that holds a registry with a champion at `/state`, such as the repository after the training pipeline has run, or a checkout of the `live` branch:

```bash
docker build -t grid-forecast .
docker run --rm -p 8000:8000 -v "$PWD:/state" grid-forecast
```

Add `-v "$PWD/data/live:/app/data/live"` to serve days after the snapshot. MLflow records where each model's files are as an absolute path; the registry loads the champion from wherever its state folder is now, so a folder written on the schedule's runner and mounted at `/state` still works.

### The app: monitoring and the review queue

[`app/`](app/streamlit_app.py) is a Streamlit app with two pages. Start it, then open port 8501 (in a Codespace, it is forwarded):

```bash
uv run streamlit run app/streamlit_app.py
```

It reads the prediction log from the same state folder as the batch job. To fill one on the snapshot, register a champion and replay the daily job over the snapshot's last four weeks:

```bash
uv run python -m grid_forecast.pipeline
uv run python -m grid_forecast.batch --since 2026-11-02 --today 2026-11-29
```

**Monitoring** shows each operator's MAPE over the most recent scored target days for the model forecast, the served forecast and both yardsticks, and each day's MAPE over time, one panel per operator. Under them, for reviewed days that have been scored, it compares the model forecast's MAPE with the served forecast's. That shows whether reviews helped.

**Review queue** lists operator target days that aren't scored yet and whose model forecast differs from the operator forecast by more than the threshold in [`config/review.yaml`](config/review.yaml), 15%. The difference is the day's mean hourly gap between the two, as a share of the model forecast. The operator forecast comes from EIA, which posts it before the issue time; the refresh fetches it for tomorrow. Pick a day to see the model, operator and naive forecasts hour by hour, then:

- **Accept**: the model forecast stays the served forecast.
- **Override**: the operator forecast becomes the served forecast for every hour of that operator's target day that has one. The model forecast stays in the log.

One review covers one operator's whole target day, and each day is reviewed once. Decisions go to `predictions/reviews.parquet` beside the prediction log: the operator, the target day, the decision, the difference, the reviewer's name and the time. The logic is in [`review.py`](src/grid_forecast/review.py); the pages only show it. PSCO waits in the queue every day, because its operator forecast has run 20 to 29% low since spring 2026. Accepting is the right call there, and the queue shows why it still asks.

### Retraining and approved promotion

The schedule retrains every Monday on the `live` branch with `--await-approval`. The candidate is registered and the promotion gate's decision is logged and tagged on it, as at level 1, but a candidate that passes no longer becomes champion on its own: it waits for a person. The run's summary on the Actions page shows the scores, the gate's reason and the candidate's version. The only exception is the first champion: with none to replace, the first candidate that passes becomes champion, so a new `live` branch can forecast.

To approve a candidate, run [`.github/workflows/promote.yml`](.github/workflows/promote.yml) by hand (Actions > Promote a candidate > Run workflow, or `gh workflow run promote.yml -f version=7`). It moves the `champion` alias in the `live` branch's registry and pushes `live`; the next daily run forecasts with it. A version that failed the gate, a version not in the registry, or the current champion is refused. Approving an earlier version rolls back. The gate's decision on a version is the one made when it was trained, against the champion of that day: approving an older version chooses it over the current champion without comparing the two again, so check the runs in the MLflow UI first. Each approval adds a row to `approvals.csv` on `live`: the version, the one it replaced, who approved it and when. The workflow shares the daily job's concurrency group, so the two never push `live` at once.

On a local registry, the same step is

```bash
uv run python -m grid_forecast.pipeline --await-approval
uv run python -m grid_forecast.promote 2 --approver "your name"
```

Without `--await-approval`, the pipeline promotes as at level 1, so a fresh copy still goes from training to serving in one step.

## Get started

**Colab:** open a notebook from its badge in [`notebooks/`](notebooks/README.md) and run it top to bottom. Its first cell clones the repository and installs `requirements-colab.txt`.

**Codespaces or a local devcontainer:** open the repository in a Codespace. The devcontainer installs everything from `uv.lock` and forwards ports 5000 (MLflow), 8000 (FastAPI) and 8501 (Streamlit). To serve all three on the snapshot, registering a champion and filling the prediction log first if they aren't there yet:

```bash
bash scripts/serve_all.sh
```

**Locally with [uv](https://docs.astral.sh/uv/):**

```bash
uv sync
```

```bash
uv run pytest
```

## Layout

| Path | Holds |
|---|---|
| `src/grid_forecast/` | The pipeline code |
| `app/` | The Streamlit app: monitoring and the review queue |
| `notebooks/` | Notebooks, the Colab entry point |
| `config/` | Operators, validation rules, the promotion gate, model parameters, monitoring and the review queue's threshold: what labs change |
| `models/` | The level-0 model file, saved by the train notebook |
| `scripts/` | The weather-point check, and `serve_all.sh`, which starts the MLflow UI, the API and the app |
| `data/` | The committed snapshot (`data/snapshot/`) |
| `tests/` | pytest tests |
| `Dockerfile` | The API's container |
| `docs/` | Model card, design document, architecture diagrams and ADRs |

## Data

Two sources, both fetched with no account and no key. `data/snapshot/` holds a fixed copy, committed so that lessons and labs reproduce. It is re-cut between terms. `python -m grid_forecast.refresh` fetches what has arrived since, into `data/live/`, which is not committed to `main`; the schedule commits it to the `live` branch. The refresh holds only the new days, and its observed weather stops at yesterday.

| File | What it holds | Window |
|---|---|---|
| `eia930_demand.parquet` | EIA-930 rows for the six operators, with EIA's own column names and values: demand and the operator forecast, hourly | Data Date 2023-12-01 to 2026-11-30 |
| `weather_forecast.parquet` | Hourly weather forecasts made 48 hours before each hour, at each weather point. The model uses these | 2024-02-01 to 2026-12-01, UTC |
| `weather_observed.parquet` | Hourly observed weather at the same points. The model never uses it; stage 8's flawed variant and the weather-point check below do | 2024-02-01 to 2026-12-01, UTC |

The demand rows are **raw**. Missing hours, repeated local times when daylight saving time ends, and zero or negative demand are left in, because validation is supposed to find them. Weather starts later than demand because Open-Meteo's archive of 48-hour-old forecasts is patchy before February 2024 ([ADR 0001](docs/adr/0001-weather-from-previous-runs-archive.md)). The earlier demand months give lagged features from the first training day. Weather runs through 2026-12-01 UTC so that it covers the last local hours of 2026-11-30. Temperatures are in °F, humidity and cloud cover in %.

### Sources and licenses

- **Demand and operator forecasts:** U.S. Energy Information Administration, [Form EIA-930](https://www.eia.gov/electricity/gridmonitor/), the six-month balance files. U.S. government data, in the public domain. EIA asks for a source line ([copyrights and reuse](https://www.eia.gov/about/copyrights_reuse.php)): *Source: U.S. Energy Information Administration, Form EIA-930, Hourly Electric Grid Monitor, accessed December 2026.*
- **Weather:** [Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Forecasts come from the [Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) and observations from the [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api). Open-Meteo's free API is for non-commercial use only ([terms](https://open-meteo.com/en/terms)). This repository uses it for teaching: a university course and a free online guide. Nothing here is sold or carries ads, and no one pays for access to the data. If you reuse this template for commercial work, you need Open-Meteo's paid API.

### The operators

One weather point per operator is a deliberate simplification. It is crudest for PJM, which spans 13 states and the District of Columbia. Each point is a city at the operator's load center, not simply its largest city. The list and the reasons are also in [`config/operators.yaml`](config/operators.yaml).

| Operator | EIA code | Weather point | In the promotion gate | Why it's here |
|---|---|---|---|---|
| ERCOT | `ERCO` | Dallas-Fort Worth | yes | Strong operator forecast, about 2% MAPE over the snapshot. Shows how good an operator forecast can be, and that the model may not beat it. |
| PJM | `PJM` | Philadelphia | yes | Strong operator forecast (about 3.5% MAPE) and the largest operator. It spans many states, so one weather point fits it worst. |
| PSCO | `PSCO` | Denver | yes | Its operator forecast drifted: off by 4 to 10% through 2025, then running 20 to 29% low from spring 2026. A simple model may beat it, and it is a real drift example. |
| NEVP | `NEVP` | Las Vegas | yes | Middling operator forecast (about 8% MAPE, worse in late 2026) that runs low, a desert summer peak, and some zero-demand hours for validation to catch. |
| CAISO | `CISO` | Sacramento | yes | Middling operator forecast (about 8% MAPE, rising each year), with solar shaping its daytime demand. |
| SRP | `SRP` | Phoenix | **no** | Demand and operator forecast agree until March 2026, then disagree by 20-35% in some months, and nobody can tell which is wrong. Forecast and monitored, but kept out of the promotion gate. |

### Weather-point check

How much of each operator's day-to-day demand does its weather point's temperature explain? `scripts/weather_point_check.py` fits daily mean demand to heating and cooling degree-days (base 65 °F), computed from the point's observed daily mean temperature, plus a weekend term. It covers whole local days from 2024-02-01 to 2026-11-30. Run on 2026-12-15:

| Operator | Weather point | R² |
|---|---|---|
| ERCOT | Dallas-Fort Worth | 0.86 |
| PJM | Philadelphia | 0.79 |
| PSCO | Denver | 0.83 |
| NEVP | Las Vegas | 0.90 |
| CAISO | Sacramento | 0.71 |
| SRP | Phoenix | 0.89 |

No point is clearly weak, so every city stayed. CAISO fits worst, as expected for a territory that runs from the Bay Area to the Los Angeles basin and spans several climates. PJM fits better than its size suggests. San Jose, the other candidate for CAISO, couldn't be compared that day because Open-Meteo's rate limit refused the download. To compare it:

```bash
uv run python scripts/weather_point_check.py --try "CAISO=San Jose:37.34,-121.89"
```

## Dependencies

`pyproject.toml` and `uv.lock` are the source of truth. The direct dependencies' versions match free Colab's preinstalled packages where Colab has them. Two files serve installs without uv:

- `requirements.txt` is the whole lock, exported, for `pip install` anywhere outside Colab.
- `requirements-colab.txt` holds only the direct dependencies, pinned as in `pyproject.toml`, for Colab's install cell. Installing the whole lock in Colab replaced Colab's own versions of packages it depends on and printed pages of conflict warnings ([ADR 0002](docs/adr/0002-colab-installs-direct-pins-only.md)).

After changing a dependency, update `requirements-colab.txt` to match `pyproject.toml`, and regenerate `requirements.txt`:

```bash
uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt
```

CI fails if `requirements.txt` and `uv.lock` disagree, or if `requirements-colab.txt` and `pyproject.toml` do.

## License

Code is under the [MIT License](LICENSE). The data keeps its own licenses, listed under **Data**.
