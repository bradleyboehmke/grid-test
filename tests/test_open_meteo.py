from datetime import date

import pandas as pd

from grid_forecast import open_meteo
from grid_forecast.config import WeatherPoint

PHX = WeatherPoint(city="Phoenix", latitude=33.45, longitude=-112.07)


def test_forecast_request_asks_for_the_48_hour_old_values():
    url, params = open_meteo.request(open_meteo.FORECAST, PHX, date(2024, 2, 1), date(2024, 2, 2))
    assert url == "https://previous-runs-api.open-meteo.com/v1/forecast"
    assert params["hourly"] == ",".join(f"{v}_previous_day2" for v in open_meteo.VARIABLES)
    assert params["timezone"] == "GMT"
    assert (params["start_date"], params["end_date"]) == ("2024-02-01", "2024-02-02")
    assert (params["latitude"], params["longitude"]) == (33.45, -112.07)


def test_observed_request_uses_the_historical_weather_archive():
    url, params = open_meteo.request(open_meteo.OBSERVED, PHX, date(2024, 2, 1), date(2024, 2, 2))
    assert url == "https://archive-api.open-meteo.com/v1/archive"
    assert params["hourly"] == ",".join(open_meteo.VARIABLES)


def test_forecast_and_observed_parse_to_the_same_columns():
    forecast = open_meteo.parse(
        {"hourly": {"time": ["2024-02-01T00:00", "2024-02-01T01:00"],
                    **{f"{v}_previous_day2": [1.0, None] for v in open_meteo.VARIABLES}}},
        operator="SRP",
    )
    observed = open_meteo.parse(
        {"hourly": {"time": ["2024-02-01T00:00"], **{v: [2.0] for v in open_meteo.VARIABLES}}},
        operator="SRP",
    )
    assert list(forecast.columns) == list(observed.columns) == ["operator", "time_utc", *open_meteo.VARIABLES]
    assert forecast["time_utc"].iloc[0] == pd.Timestamp("2024-02-01T00:00", tz="UTC")
    assert forecast["operator"].iloc[0] == "SRP"
    assert pd.isna(forecast["temperature_2m"].iloc[1])  # gaps stay in


def test_years_split_a_long_window_into_calendar_year_chunks():
    assert open_meteo.year_chunks(date(2024, 2, 1), date(2025, 3, 5)) == [
        (date(2024, 2, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 3, 5)),
    ]


class _Response:
    def __init__(self, status, payload=None):
        self.status_code, self._payload, self.text = status, payload, "limit"

    def json(self):
        return self._payload


def test_fetch_retries_when_rate_limited(monkeypatch):
    payload = {"hourly": {"time": ["2024-02-01T00:00"], **{v: [1.0] for v in open_meteo.VARIABLES}}}
    replies = iter([_Response(429), _Response(200, payload)])
    monkeypatch.setattr(open_meteo.requests, "get", lambda *a, **k: next(replies))
    monkeypatch.setattr(open_meteo.time, "sleep", lambda s: None)
    df = open_meteo.fetch(open_meteo.OBSERVED, "SRP", PHX, date(2024, 2, 1), date(2024, 2, 1))
    assert len(df) == 1


def test_fetch_gives_up_after_the_last_retry(monkeypatch):
    monkeypatch.setattr(open_meteo.requests, "get", lambda *a, **k: _Response(429))
    monkeypatch.setattr(open_meteo.time, "sleep", lambda s: None)
    import pytest

    with pytest.raises(RuntimeError, match="429"):
        open_meteo.fetch(open_meteo.OBSERVED, "SRP", PHX, date(2024, 2, 1), date(2024, 2, 1))


def test_fetch_retries_a_dropped_connection(monkeypatch):
    payload = {"hourly": {"time": ["2024-02-01T00:00"], **{v: [1.0] for v in open_meteo.VARIABLES}}}
    replies = iter([open_meteo.requests.ConnectionError("reset"), _Response(200, payload)])

    def get(*a, **k):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(open_meteo.requests, "get", get)
    monkeypatch.setattr(open_meteo.time, "sleep", lambda s: None)
    assert len(open_meteo.fetch(open_meteo.OBSERVED, "SRP", PHX, date(2024, 2, 1), date(2024, 2, 1))) == 1


def test_fetch_retries_server_errors_and_broken_bodies(monkeypatch):
    payload = {"hourly": {"time": ["2024-02-01T00:00"], **{v: [1.0] for v in open_meteo.VARIABLES}}}

    class Broken(_Response):
        def json(self):
            raise ValueError("truncated")

    replies = iter([_Response(503), open_meteo.requests.exceptions.ChunkedEncodingError("cut"), Broken(200), _Response(200, payload)])

    def get(*a, **k):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(open_meteo.requests, "get", get)
    monkeypatch.setattr(open_meteo.time, "sleep", lambda s: None)
    assert len(open_meteo.fetch(open_meteo.OBSERVED, "SRP", PHX, date(2024, 2, 1), date(2024, 2, 1))) == 1


def test_a_missing_variable_names_itself():
    import pytest

    with pytest.raises(KeyError, match="cloud_cover"):
        open_meteo.parse({"hourly": {"time": [], "temperature_2m": [], "relative_humidity_2m": []}}, "SRP")
