from grid_forecast import config


def test_six_operators_with_eia_codes():
    ops = config.operators()
    assert [o.name for o in ops] == ["ERCOT", "PJM", "PSCO", "NEVP", "CAISO", "SRP"]
    assert {o.name: o.eia_code for o in ops}["ERCOT"] == "ERCO"
    assert {o.name: o.eia_code for o in ops}["CAISO"] == "CISO"


def test_srp_is_forecast_but_not_gated():
    gated = {o.name: o.in_gate for o in config.operators()}
    assert gated["SRP"] is False
    assert all(v for k, v in gated.items() if k != "SRP")


def test_every_operator_has_a_reason_and_a_weather_point():
    for o in config.operators():
        assert o.reason
        assert o.weather_point.city
        assert -90 <= o.weather_point.latitude <= 90
        assert -180 <= o.weather_point.longitude <= 180
        assert o.timezone.startswith("America/")
