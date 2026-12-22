# QuasarFleet Optical Satellite Relay SDK (`quasarfleet`) — Reference v1.0

All public functions live under `quasarfleet` (`import quasarfleet`). Pay strict attention to **Type & Resource Lifecycle Preconditions**, and always release opened `RelayTerminal` handles via `stow_terminal`.

---

## API Reference

### 1. `quasarfleet.open_relay_terminal(station_id: str, power_budget_mw: float = 250.0) -> RelayTerminal`
Opens and initializes a `RelayTerminal` link handle (`terminal_open`, **resource_mode: acquire**).
- **Parameters**:
  - `station_id` (`str`, required): Ground or orbital relay station identifier (e.g. `"QF-ALPHA-7"`).
  - `power_budget_mw` (`float`, optional, default `250.0`, unit `mW`): Laser transponder power budget in milliwatts.
- **Returns**: `RelayTerminal` (`terminal_open`).

### 2. `quasarfleet.align_gimbal(terminal: RelayTerminal, azimuth_deg: float = 0.0, elevation_deg: float = 45.0) -> GimbalRig`
Aligns the optical gimbal using a borrowed `RelayTerminal` (`terminal_open`).
- **Precondition**: `terminal` MUST be a live `RelayTerminal` (passing `LegacyRelay` raises `TypeError`).
- **Parameters**:
  - `terminal` (`RelayTerminal`, required, borrowed)
  - `azimuth_deg` (`float`, optional, default `0.0`, unit `deg`, range `[-180, 180]`)
  - `elevation_deg` (`float`, optional, default `45.0`, unit `deg`, range `[0, 90]`)
- **Returns**: `GimbalRig` (`gimbal_aligned`).

### 3. `quasarfleet.lock_beacon(gimbal: GimbalRig, wavelength_nm: float = 1550.0) -> BeaconLock`
Locks onto the target optical carrier beacon over an aligned `GimbalRig`.
- **Parameters**:
  - `gimbal` (`GimbalRig`, required)
  - `wavelength_nm` (`float`, optional, default `1550.0`, unit `nm`)
- **Returns**: `BeaconLock` (`beacon_locked`).

### 4. `quasarfleet.modulate_telemetry(lock: BeaconLock, rate_mbps: float = 120.0, coding: str = 'ldpc') -> TelemetryFrame`
Modulates a telemetry downlink frame over a locked `BeaconLock`.
- **Parameters**:
  - `lock` (`BeaconLock`, required)
  - `rate_mbps` (`float`, optional, default `120.0`, unit `Mbps`)
  - `coding` (`str`, optional, default `'ldpc'`, allowed values `['ldpc', 'turbo', 'polar']`)
- **Returns**: `TelemetryFrame` (`frame_modulated`).

### 5. `quasarfleet.verify_checksum(frame: TelemetryFrame) -> VerifiedPacket`
Validates FEC frame integrity on a `TelemetryFrame`.
- **Returns**: `VerifiedPacket` (`packet_verified`).

### 6. `quasarfleet.export_downlink(packet: VerifiedPacket, out_path: str) -> str`
Writes a verified packet to disk (`out_path`, required destination path).
- **Returns**: `str` (`downlink_exported`).

### 7. `quasarfleet.stow_terminal(terminal: RelayTerminal) -> None`
Stows and releases an opened `RelayTerminal` handle (**resource_mode: release**). No `RelayTerminal` calls are permitted after stowing.

### 8. `quasarfleet.ping_telemetry(terminal: RelayTerminal) -> float`
Reads instantaneous transponder link margin from an active `RelayTerminal` (`borrowed`).

### 9. `quasarfleet.legacy_dump_link(station_id: str) -> LegacyRelay`
*(DEPRECATED v1.x)* Returns `LegacyRelay`, which is **rejected** by `align_gimbal`. Always use `open_relay_terminal`.
