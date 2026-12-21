"""Day-ahead hourly electricity demand forecasts for six U.S. grid operators."""

import os
from importlib.metadata import PackageNotFoundError, version

# Keep MLflow and Great Expectations from phoning home or printing hints, in Colab too.
for _name, _value in {"MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1",
                      "GX_ANALYTICS_ENABLED": "false"}.items():
    os.environ.setdefault(_name, _value)

try:
    __version__ = version("grid-forecast")
except PackageNotFoundError:  # imported from src/ without installing, as in Colab
    __version__ = "0.0.0+src"
