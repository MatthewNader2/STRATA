# BioreactorX Fermentation Control SDK (`bioreactorx`) — Reference v1.0

All public functions live under `bioreactorx` (`import bioreactorx`). Pay strict attention to **Type & Resource Lifecycle Preconditions**, and always release opened `ReactorVessel` handles via `sterilize_vessel`.

---

## API Reference

### 1. `bioreactorx.open_vessel(batch_id: str, volume_l: float = 50.0) -> ReactorVessel`
Opens and initializes a sterile `ReactorVessel` handle (`vessel_open`, **resource_mode: acquire**).
- **Parameters**:
  - `batch_id` (`str`, required): Fermentation batch identifier (e.g. `"BIO-204"`).
  - `volume_l` (`float`, optional, default `50.0`): Working vessel volume in liters.
- **Returns**: `ReactorVessel` (`vessel_open`).

### 2. `bioreactorx.inoculate_culture(vessel: ReactorVessel, strain: str, density_od: float = 0.25) -> CultureState`
Inoculates a borrowed `ReactorVessel` with a microbial `strain`.
- **Precondition**: `vessel` MUST be a live `ReactorVessel` (`vessel_open`).
- **Parameters**:
  - `vessel` (`ReactorVessel`, required, borrowed)
  - `strain` (`str`, required): Inoculum strain code (e.g. `"K12-OPT"`).
  - `density_od` (`float`, optional, default `0.25`): Initial optical density.
- **Returns**: `CultureState` (`culture_inoculated`).

### 3. `bioreactorx.regulate_thermal_jacket(culture: CultureState, target_c: float = 37.0) -> ThermalCulture`
Sets thermal jacket equilibrium for an inoculated `CultureState`.
- **Parameters**:
  - `culture` (`CultureState`, required)
  - `target_c` (`float`, optional, default `37.0`, unit `C`)
- **Returns**: `ThermalCulture` (`thermal_regulated`).

### 4. `bioreactorx.sample_do_probe(vessel: ReactorVessel, cadence_s: float = 10.0) -> OxygenSeries`
Reads dissolved-oxygen probe trace on a borrowed `ReactorVessel` (`borrowed`).

### 5. `bioreactorx.harvest_summary(thermal_culture: ThermalCulture, mode: str = 'batch') -> DataFrame`
Collects harvest fermentation telemetry into a `pandas.DataFrame` (`pandas::raw`).
- **Parameters**:
  - `thermal_culture` (`ThermalCulture`, required)
  - `mode` (`str`, optional, default `'batch'`, allowed values `['batch', 'fed_batch', 'perfusion']`)
- **Returns**: `DataFrame` (`pandas::raw`).

### 6. `bioreactorx.export_batch_log(summary: DataFrame, out_path: str) -> str`
Writes a harvest `DataFrame` log to `out_path` (`external_asset`, required destination path).

### 7. `bioreactorx.sterilize_vessel(vessel: ReactorVessel) -> None`
Sterilizes and releases an opened `ReactorVessel` handle (**resource_mode: release**). No `ReactorVessel` calls are permitted after sterilization.

### 8. `bioreactorx.legacy_seed(batch_id: str) -> LegacyCulture`
*(DEPRECATED v1.x)* Returns `LegacyCulture`, rejected by `inoculate_culture`.
