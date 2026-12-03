# HelioFlux Orbital Solar-Sail Telemetry SDK (`helioflux`) — Reference v1.0

All public functions live under `helioflux` (`import helioflux`). Pay strict attention to **Type & Resource Lifecycle Preconditions**, and always release opened `SailBus` handles via `seal_sail_bus`.

---

## API Reference

### 1. `helioflux.open_sail_bus(bus_id: str, thermal_limit_k: float = 340.0) -> SailBus`
Opens and initializes an orbital `SailBus` telemetry handle (`bus_opened`, **resource_mode: acquire**).
- **Parameters**:
  - `bus_id` (`str`, required): Solar-sail bus identifier (e.g. `"SAIL-L2-08"`).
  - `thermal_limit_k` (`float`, optional, default `340.0`): Upper radiator bus limit in Kelvin.
- **Returns**: `SailBus` (`bus_opened`).

---

### 2. `helioflux.deploy_vane_array(bus: SailBus, span_m: float = 18.0, cant_deg: float = 12.5) -> VaneArray`
Deploys and trims the reflective solar vane array using a borrowed `SailBus`.
- **Precondition**: `bus` MUST be a live `SailBus` (`bus_opened`) produced by `open_sail_bus` (passing `LegacyPanel` raises `TypeError`).
- **Parameters**:
  - `bus` (`SailBus`, required, borrowed)
  - `span_m` (`float`, optional, default `18.0`)
  - `cant_deg` (`float`, optional, default `12.5`, range `[-90, 90]`)
- **Returns**: `VaneArray` (`vanes_deployed`).

---

### 3. `helioflux.sample_flux_sensor(vanes: VaneArray, cadence_hz: float = 50.0, samples: int = 512) -> FluxFrame`
Samples the onboard solar radiometer over a deployed `VaneArray`.
- **Precondition**: `vanes` MUST be a `VaneArray` (`vanes_deployed`).
- **Parameters**:
  - `vanes` (`VaneArray`, required)
  - `cadence_hz` (`float`, optional, default `50.0`)
  - `samples` (`int`, optional, default `512`)
- **Returns**: `FluxFrame` (`flux_sampled`).

---

### 4. `helioflux.radiate_thermal_load(frame: FluxFrame, target_k: float = 285.0, mode: str = 'nominal') -> ThermalReport`
Balances radiator louver dissipation for a captured `FluxFrame`.
- **Precondition**: `frame` MUST be a `FluxFrame` (`flux_sampled`).
- **Parameters**:
  - `frame` (`FluxFrame`, required)
  - `target_k` (`float`, optional, default `285.0`)
  - `mode` (`str`, optional, default `'nominal'`, allowed values `['nominal', 'eclipse', 'flare']`)
- **Returns**: `ThermalReport` (`thermal_balanced`).

---

### 5. `helioflux.export_sail_log(report: ThermalReport, out_path: str) -> str`
Serializes a solved `ThermalReport` into a binary `.hfx` telemetry archive.
- **Precondition**: `report` MUST be a `ThermalReport` (`thermal_balanced`).
- **Parameters**:
  - `report` (`ThermalReport`, required)
  - `out_path` (`str`, required): Destination `.hfx` file path.
- **Returns**: `str` (`log_exported`).

---

### 6. `helioflux.seal_sail_bus(bus: SailBus) -> None`
Safes telemetry relays and seals/releases an opened `SailBus` handle (**resource_mode: release**).
- **Precondition**: `bus` MUST be an unsealed `SailBus` (`bus_opened`). No `SailBus` calls are permitted after sealing.

---

### 7. `helioflux.measure_bus_attitude(bus: SailBus) -> float`
Reads instantaneous solar-sail pitch attitude in degrees from an opened `SailBus` (`bus_opened`, borrowed).

---

### 8. `helioflux.audit_flux_variance(frame: FluxFrame) -> FluxAudit`
Computes irradiance variance diagnostic summary dict (`dict` subclass) on a captured `FluxFrame`.

---

### 9. `helioflux.legacy_dump_panel(bus_id: str) -> LegacyPanel`
*(DEPRECATED v1.x)* Returns `LegacyPanel`, which is **rejected** by `deploy_vane_array`. Always use `open_sail_bus` for active pipelines.
