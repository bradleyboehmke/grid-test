from datetime import date

import pytest

from grid_forecast import refresh, snapshot


def test_refresh_starts_where_the_snapshot_stops():
    w = refresh.windows(through=date(2026, 12, 14), today=date(2026, 12, 15))
    assert w.demand[0] == date(2026, 12, 1)
    # The snapshot's weather already runs through 2026-12-01 UTC.
    assert w.weather_forecast[0] == date(2026, 12, 2)


def test_demand_runs_through_tomorrow_for_the_operator_forecast_the_review_queue_compares():
    # EIA posts each operator's day-ahead forecast for tomorrow before the issue time;
    # tomorrow's demand itself isn't reported yet, so those rows hold the forecast alone.
    w = refresh.windows(through=date(2026, 12, 14), today=date(2026, 12, 14))
    assert w.demand == (date(2026, 12, 1), date(2026, 12, 15))


def test_the_weather_forecast_covers_every_hour_of_tomorrow():
    # Run on the 14th, the daily job forecasts the 15th, whose last Pacific hour ends 08:00 UTC on the 16th.
    w = refresh.windows(through=date(2026, 12, 14), today=date(2026, 12, 14))
    assert w.weather_forecast[1] == date(2026, 12, 16)


def test_observed_weather_stops_at_yesterday():
    # The Historical Weather API has nothing for today or later.
    w = refresh.windows(through=date(2026, 12, 15), today=date(2026, 12, 15))
    assert w.weather_observed == (date(2026, 12, 2), date(2026, 12, 14))


def test_refresh_needs_a_date_after_the_snapshot():
    with pytest.raises(ValueError, match="after the snapshot"):
        refresh.windows(through=snapshot.END, today=date(2026, 12, 15))
