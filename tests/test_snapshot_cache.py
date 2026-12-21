from datetime import date

import pandas as pd

from grid_forecast import config, open_meteo, snapshot


def test_cache_is_keyed_on_the_weather_point(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(kind, name, point, start, end):
        calls.append(point)
        return pd.DataFrame({"operator": [name]})

    monkeypatch.setattr(open_meteo, "fetch", fake_fetch)
    snapshot.weather(open_meteo.OBSERVED, date(2024, 2, 1), date(2024, 2, 2), tmp_path)
    moved = [
        config.Operator(**{**o.__dict__, "weather_point": config.WeatherPoint("Elsewhere", 1.0, 2.0)})
        for o in config.operators()
    ]
    monkeypatch.setattr(config, "operators", lambda: moved)
    snapshot.weather(open_meteo.OBSERVED, date(2024, 2, 1), date(2024, 2, 2), tmp_path)
    assert len(calls) == 12  # nothing served from the first points' cache
