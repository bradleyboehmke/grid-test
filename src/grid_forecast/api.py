"""Level 2's FastAPI service: the champion's model forecast for one target hour, on request.

    uvicorn grid_forecast.api:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000/docs. In a Codespace, port 8000 is forwarded.

A request names an operator, a target day and a target hour, nothing more: the service
builds the features itself, with the same code as training and the daily batch job, from
the snapshot plus whatever `python -m grid_forecast.refresh` has fetched into data/live.
So it answers for any target hour whose weather forecast and demand from 48 hours before
are on hand, and its answer for tomorrow matches the daily job's.

At startup it loads the registry's champion from the state folder (the repository, or
the folder GRID_FORECAST_STATE names), and the data, and keeps both until it restarts:
restart it after a promotion or a refresh. Requests are not
written to the prediction log: the daily job's forecast is the one the system stands
behind.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, datetime
from enum import Enum
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from grid_forecast import config, data, model, pipeline, registry

OperatorName = Enum("OperatorName", {o.name: o.name for o in config.operators()}, type=str)


class ForecastRequest(BaseModel):
    """One operator's target hour. Anything else in the request is refused."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "examples": [{"operator": "ERCOT", "target_day": "2026-11-30", "hour": 18}]})

    operator: OperatorName = Field(description="The grid operator, as config/operators.yaml names it")
    target_day: date = Field(description="The day being forecast, in the operator's local time")
    hour: int = Field(ge=1, le=25, description="The target hour, 1 to 24 as EIA numbers them in local time "
                                               "(23 hours on the day daylight saving time starts, 25 when it ends)")


class ForecastResponse(BaseModel):
    """The champion's model forecast for the requested target hour, with the naive forecast beside it."""

    operator: str
    target_day: date
    hour: int
    time_utc: datetime = Field(description="The end of the target hour, in UTC, as EIA keys it")
    model_forecast: float = Field(description="The champion's forecast of demand, MW")
    naive_forecast: float | None = Field(description="Demand at the same local hour a week earlier, MW")
    model_version: str = Field(description="The champion's version in the registry")


class Health(BaseModel):
    """The service is up, and which champion version it loaded."""

    status: str
    model_version: str


def create_app(state: Path | None = None, loaded: tuple[pd.DataFrame, pd.DataFrame] | None = None) -> FastAPI:
    """The service. state is the pipeline's state folder; loaded is (demand, weather) from data.load."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.champion = registry.require_champion(state or pipeline.state_dir())
        app.state.demand, app.state.weather = loaded or data.load(live=True)
        app.state.days = {}  # target day -> that day's forecast for every operator
        yield

    app = FastAPI(title="Grid demand forecasting", lifespan=lifespan,
                  summary="The champion's day-ahead demand forecast for one operator's target hour.")

    @app.get("/health")
    def health() -> Health:
        return Health(status="ok", model_version=app.state.champion[1])

    @app.post("/forecast", responses={404: {"description": "The data this target day's features need isn't on hand"}})
    def forecast(request: ForecastRequest) -> ForecastResponse:
        booster, version = app.state.champion
        day = app.state.days.get(request.target_day)
        if day is None:
            try:
                day = model.forecast(booster, request.target_day, app.state.demand, app.state.weather)
            except ValueError as e:
                raise HTTPException(status_code=404, detail=str(e)) from e
            app.state.days[request.target_day] = day
        operator_hours = day.loc[day["operator"] == request.operator.value]
        row = operator_hours.loc[operator_hours["hour"] == request.hour]
        if row.empty:
            raise HTTPException(status_code=422, detail=f"{request.target_day} has {len(operator_hours)} target hours for "
                                                        f"{request.operator.value}; there is no hour {request.hour}.")
        row = row.iloc[0]
        return ForecastResponse(operator=request.operator.value, target_day=request.target_day, hour=request.hour,
                                time_utc=row["time_utc"].to_pydatetime(), model_forecast=row["model_forecast"],
                                naive_forecast=None if pd.isna(row["naive_forecast"]) else row["naive_forecast"],
                                model_version=version)

    return app


app = create_app()
