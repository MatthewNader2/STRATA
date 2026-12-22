"""Runtime stub for the held-out blind BioreactorX fermentation SDK."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ReactorVessel:
    batch_id: str
    volume_l: float
    sterilized: bool = False


@dataclass
class CultureState:
    batch_id: str
    strain: str
    density_od: float


@dataclass
class ThermalCulture:
    batch_id: str
    strain: str
    target_c: float


@dataclass
class OxygenSeries:
    batch_id: str
    cadence_s: float


@dataclass
class LegacyCulture:
    batch_id: str


def open_vessel(batch_id: str, volume_l: float = 50.0) -> ReactorVessel:
    if not batch_id:
        raise ValueError("batch_id must be non-empty")
    return ReactorVessel(batch_id=str(batch_id), volume_l=float(volume_l))


def inoculate_culture(
    vessel: ReactorVessel, strain: str, density_od: float = 0.25
) -> CultureState:
    if not isinstance(vessel, ReactorVessel) or vessel.sterilized:
        raise TypeError("Expected open ReactorVessel")
    if not strain:
        raise ValueError("strain must be non-empty")
    return CultureState(vessel.batch_id, str(strain), float(density_od))


def regulate_thermal_jacket(
    culture: CultureState, target_c: float = 37.0
) -> ThermalCulture:
    if not isinstance(culture, CultureState):
        raise TypeError("Expected CultureState")
    return ThermalCulture(culture.batch_id, culture.strain, float(target_c))


def sample_do_probe(vessel: ReactorVessel, cadence_s: float = 10.0) -> OxygenSeries:
    if not isinstance(vessel, ReactorVessel) or vessel.sterilized:
        raise TypeError("Expected open ReactorVessel")
    return OxygenSeries(vessel.batch_id, float(cadence_s))


def harvest_summary(thermal_culture: ThermalCulture, mode: str = "batch") -> Any:
    import pandas as pd

    if not isinstance(thermal_culture, ThermalCulture):
        raise TypeError("Expected ThermalCulture")
    if mode not in ("batch", "fed_batch", "perfusion"):
        raise ValueError(f"Unsupported mode: {mode}")
    return pd.DataFrame(
        [
            {
                "batch_id": thermal_culture.batch_id,
                "strain": thermal_culture.strain,
                "target_c": thermal_culture.target_c,
                "mode": mode,
            }
        ]
    )


def export_batch_log(summary: Any, out_path: str) -> str:
    Path(out_path).write_text(str(summary) + "\n", encoding="utf-8")
    return str(out_path)


def sterilize_vessel(vessel: ReactorVessel) -> None:
    if not isinstance(vessel, ReactorVessel) or vessel.sterilized:
        raise TypeError("Expected active ReactorVessel")
    vessel.sterilized = True


def legacy_seed(batch_id: str) -> LegacyCulture:
    return LegacyCulture(str(batch_id))
