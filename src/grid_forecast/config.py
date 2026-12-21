"""The choices labs change, read from config/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@dataclass(frozen=True)
class WeatherPoint:
    city: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Operator:
    name: str
    eia_code: str
    timezone: str
    in_gate: bool
    reason: str
    weather_point: WeatherPoint


def operators(path: Path = CONFIG_DIR / "operators.yaml") -> list[Operator]:
    raw = yaml.safe_load(path.read_text())["operators"]
    return [
        Operator(**{**o, "weather_point": WeatherPoint(**o["weather_point"])}) for o in raw
    ]
