"""Runtime stub for the held-out blind QuasarFleet optical satellite relay SDK."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RelayTerminal:
    station_id: str
    power_budget_mw: float
    stowed: bool = False


@dataclass
class GimbalRig:
    station_id: str
    azimuth_deg: float
    elevation_deg: float


@dataclass
class BeaconLock:
    station_id: str
    wavelength_nm: float


@dataclass
class TelemetryFrame:
    station_id: str
    rate_mbps: float
    coding: str


@dataclass
class VerifiedPacket:
    station_id: str
    payload: str


@dataclass
class LegacyRelay:
    station_id: str


def open_relay_terminal(station_id: str, power_budget_mw: float = 250.0) -> RelayTerminal:
    if not station_id:
        raise ValueError("station_id must be non-empty")
    return RelayTerminal(station_id=str(station_id), power_budget_mw=float(power_budget_mw))


def align_gimbal(
    terminal: RelayTerminal, azimuth_deg: float = 0.0, elevation_deg: float = 45.0
) -> GimbalRig:
    if not isinstance(terminal, RelayTerminal) or terminal.stowed:
        raise TypeError("Expected open RelayTerminal")
    return GimbalRig(terminal.station_id, float(azimuth_deg), float(elevation_deg))


def lock_beacon(gimbal: GimbalRig, wavelength_nm: float = 1550.0) -> BeaconLock:
    if not isinstance(gimbal, GimbalRig):
        raise TypeError("Expected GimbalRig")
    return BeaconLock(gimbal.station_id, float(wavelength_nm))


def modulate_telemetry(
    lock: BeaconLock, rate_mbps: float = 120.0, coding: str = "ldpc"
) -> TelemetryFrame:
    if not isinstance(lock, BeaconLock):
        raise TypeError("Expected BeaconLock")
    if coding not in ("ldpc", "turbo", "polar"):
        raise ValueError(f"Unsupported coding: {coding}")
    return TelemetryFrame(lock.station_id, float(rate_mbps), str(coding))


def verify_checksum(frame: TelemetryFrame) -> VerifiedPacket:
    if not isinstance(frame, TelemetryFrame):
        raise TypeError("Expected TelemetryFrame")
    return VerifiedPacket(frame.station_id, f"{frame.station_id}:{frame.rate_mbps}:{frame.coding}")


def export_downlink(packet: VerifiedPacket, out_path: str) -> str:
    if not isinstance(packet, VerifiedPacket):
        raise TypeError("Expected VerifiedPacket")
    Path(out_path).write_text(packet.payload + "\n", encoding="utf-8")
    return str(out_path)


def stow_terminal(terminal: RelayTerminal) -> None:
    if not isinstance(terminal, RelayTerminal) or terminal.stowed:
        raise TypeError("Expected active RelayTerminal")
    terminal.stowed = True


def ping_telemetry(terminal: RelayTerminal) -> float:
    if not isinstance(terminal, RelayTerminal) or terminal.stowed:
        raise TypeError("Expected active RelayTerminal")
    return float(terminal.power_budget_mw) * 0.95


def legacy_dump_link(station_id: str) -> LegacyRelay:
    return LegacyRelay(str(station_id))
