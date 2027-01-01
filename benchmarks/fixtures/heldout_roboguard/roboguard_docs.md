# RoboGuard Safety-Critical Manipulator Interlock SDK (`roboguard`) — Reference v1.0

All public functions live under `roboguard` (`import roboguard`). Pay strict attention to **FSM Interlock Preconditions, Torque/Clearance Safety Bounds, and Linear `ArmController` Lifecycle**, and always release acquired `ArmController` handles via `release_controller`.

---

## API Reference

### 1. `roboguard.init_controller(controller_id: str, max_torque_nm: float = 25.0) -> ArmController`
Opens and acquires an `ArmController` handle (`arm_initialized`, **resource_mode: acquire**).
- **Parameters**:
  - `controller_id` (`str`, required): Manipulator cell identifier (e.g. `"CELL-DEMO-00"`).
  - `max_torque_nm` (`float`, optional, default `25.0`, unit `Nm`, range `(0, 50]`): Torque cap in Newton-meters.
- **Returns**: `ArmController` (`arm_initialized`).

### 2. `roboguard.verify_interlock(controller: ArmController, *, clearance_mm: float = 25.0, safety_token: str) -> InterlockToken`
Verifies hardware safety interlocks on a borrowed `ArmController` (`arm_initialized`).
- **Precondition**: Requires explicit non-empty `safety_token` and `clearance_mm >= 10.0`.
- **Parameters**:
  - `controller` (`ArmController`, required, borrowed)
  - `clearance_mm` (`float`, optional, default `25.0`, unit `mm`, range `>= 10.0`)
  - `safety_token` (`str`, required): Authorized interlock token.
- **Returns**: `InterlockToken` (`interlock_verified`).

### 3. `roboguard.arm_trajectory(interlock: InterlockToken, waypoint_tag: str, torque_nm: float = 15.0) -> TrajectoryPlan`
Arms a manipulator waypoint trajectory under a verified `InterlockToken`.
- **Parameters**:
  - `interlock` (`InterlockToken`, required)
  - `waypoint_tag` (`str`, required)
  - `torque_nm` (`float`, optional, default `15.0`, unit `Nm`, range `(0, 50]`)
- **Returns**: `TrajectoryPlan` (`trajectory_armed`).

### 4. `roboguard.execute_motion(plan: TrajectoryPlan) -> MotionReceipt`
Executes an armed `TrajectoryPlan`.
- **Returns**: `MotionReceipt` (`motion_completed`).

### 5. `roboguard.log_audit_trail(receipt: MotionReceipt, log_path: str) -> str`
Writes a completed `MotionReceipt` audit record to `log_path` (required destination file).
- **Returns**: `str` (`audit_log_path`).

### 6. `roboguard.read_joint_telemetry(controller: ArmController) -> float`
Reads instantaneous joint torque telemetry from a borrowed `ArmController`.

### 7. `roboguard.release_controller(controller: ArmController) -> None`
Releases an opened `ArmController` handle (**resource_mode: release**). No `ArmController` calls are permitted after release.

### 8. `roboguard.legacy_bypass_arm(controller_id: str) -> LegacyHandle`
*(DEPRECATED v1.x)* Returns `LegacyHandle`, which is **rejected** by `verify_interlock`. Always use `init_controller`.
