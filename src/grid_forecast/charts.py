"""Shared chart colors, so an operator or a forecast keeps one color in every notebook.

The first six slots of a validated colorblind-safe categorical palette, in fixed order:
operators in config order, then the forecasts. Actuals are a neutral ink, not a slot.
"""

from grid_forecast import config

_SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

OPERATOR_COLORS = dict(zip([o.name for o in config.operators()], _SLOTS))
FORECAST_COLORS = {"model forecast": _SLOTS[0], "naive forecast": _SLOTS[1], "operator forecast": _SLOTS[2],
                   "served forecast": _SLOTS[3]}
ACTUALS_COLOR = "#3d3d3d"
TEMPLATE = "plotly_white"
