# AirSim Zero-Shot Evaluation & Presentation Suite (NTNU RL Teacher vs. Distilled Student)

Evaluates **NTNU's pre-trained active-perception RL teacher** (`Active+Grid+n_t`, arXiv 2602.01266) and **Eduardo's Aerial Gym-distilled students** (`student_ceiling_dagger_r4.pt`, `student_ceiling_bc.pt`) **zero-shot** in Microsoft AirSim (Unreal Engine 4) inside a visually rich enclosed 3D corridor matching the paper's evaluation environment.

## Quick start

```powershell
# 1. Record a 1080p full-bleed side-by-side Teacher vs. Student showcase clip (Fig. 6-style baffled corridor)
pwsh airsim_ntnu\run_airsim.ps1 -Mode showcase -Seed 42 -Policies "teacher,dagger_r4" -Record

# 2. Live interactive preview window on a 30-obstacle corridor
pwsh airsim_ntnu\run_airsim.ps1 -Mode compare -Obstacles "30" -Seed 30100 -Policies "teacher,dagger_r4" -Show -Record

# 3. Full paired batch evaluation across 0 / 10 / 20 / 30 obstacles
pwsh airsim_ntnu\run_airsim.ps1 -Mode eval -Obstacles "0,10,20,30" -Episodes 10 -Seed 100 -Policies "teacher,dagger_r4,bc"

# 4. Generate presentation plots from an eval JSON
demo\.venv\Scripts\python.exe airsim_ntnu\plot_results.py results\airsim_ntnu\eval_<timestamp>.json

# 5. Run single-thread CPU latency breakdown (DCE + 3D ResNet + online mapping vs. student)
demo\.venv\Scripts\python.exe airsim_ntnu\benchmark_cpu.py
```

## Exact simulation settings (documented for reproducibility)

| Setting | Value | Rationale |
|---|---|---|
| Simulator | Microsoft AirSim v1.8.1 Windows (`Blocks.exe`) | Visually rich UE4 engine; runs natively on Windows RTX 5070 Ti |
| Control loop | Lock-stepped **10 Hz** (`dt = 0.1 s`, `simPause` + `simContinueForTime`) | Matches NTNU training rate, independent of PC speed |
| Quadrotor scale | `0.5 × 0.5 × 0.5` (`simSetObjectScale`) | AirSim's default `Quadrotor1` with prop guards is ~1.0 m wide; 0.5× matches NTNU's `d_coll = 0.4 m` quadrotor |
| Velocity controller | SimpleFlight `VelocityControllerGains(x=0.5, y=0.5, z=2.0)` | Default `kp=0.2` has `τ ≈ 0.9 s`; `kp=0.5` gives `vx(1 s) = 1.01 m/s`, `τ ≈ 0.32 s`, matching Aerial Gym's Lee controller (`τ ≈ 0.3–0.4 s`) |
| Depth camera | `active_cam`: `DepthPlanar`, `240 × 135`, **HFOV 87°**, range `0.2–10.0 m` | Exact training intrinsics (`src/config/sensor/sensor_config.py`) |
| Camera mount | `(0.60, 0.0, 0.0)` actor-local FRD (`0.30 m` world at 0.5× scale) | Empirically verified `0.00%` self-occlusion across all 9 extreme `±60° × ±45°` gimbal corners; true world offset is auto-measured per episode for the occupancy mapper |
| Actuated gimbal servo | First-order Euler (`τ = 0.25 s`, max rate `2π/3 rad/s`, pitch `±60°`, yaw `±45°`) | Exact match to `src/sensors/warp/warp_sensor.py:update` |
| Arena geometry | Enclosed box `[10, 12] × [5, 8] × [4, 6] m` with floor, 4 walls, **and ceiling** | Matches `2602.01266v1.pdf` §III.D + Eduardo's ceiling training env |
| Obstacles | Exact Aerial Gym URDF primitives (`0.1×0.5×0.5`, `0.1×1.0×1.0`, `0.1×0.1×2.0`, `0.4×0.4×0.4` m) with procedural architectural textures | Exact geometric distribution + high-contrast UE4 visuals via `simSetObjectMaterialFromTexture` |
| Start / Goal | Start `x ∈ [0.10, 0.20]`, `y,z ∈ [0.15, 0.85]`, `yaw ∈ [-π/2, π/2]`; Goal `x ∈ [0.90, 0.94]`, `y,z ∈ [0.10, 0.90]` | Exact paper ratios (`~8.5–10 m` flight); success `< 1.0 m`, timeout `15.0 s` |
| Teacher stack | `NTNUTeacher` (plain PyTorch, verified `<4e-6` vs Sample Factory) + frozen `ICRA_vae.pth` DCE (`270×480` → 64-d mean) + standalone `OccupancyMapper` (`121×81×61` @ 0.1 m, `21³` body-rotated crop) | Deterministic policy mean (`clamp(μ, -1, 1)`) and deterministic DCE mean |
| Student models | `checkpoints/eduardo/student_ceiling_dagger_r4.pt` (SHA-256 `720c9aa2…`), `student_ceiling_bc.pt` (`bffe4dde…`) imported directly via `third_party/eduardo_distill/student.py` & `student_obs.py` | Unmodified weights from `dudublad/ECE780T_Project`, zero fine-tuning |

## Known differences from Aerial Gym

- **Physics & collisions:** AirSim `SimpleFlight` + UE4 mesh contact vs. Isaac Gym PhysX + Lee controller (`0.05 N` threshold).
- **Camera offset:** `0.30 m` world forward at 0.5× scale (to clear the prop guards across `±60° × ±45°`) vs. `0.10 m` nominal in Aerial Gym.
- **No disturbances:** AirSim runs without the 5% random disturbance wrenches applied during Aerial Gym training/eval.
- **Mapping stride:** During AirSim rollouts the teacher uses `pixel_stride=2, n_free_steps=51` (`0.1 m` step spacing, `>99%` voxel parity with the exact `101 × 32k` Warp kernel); both exact and fast mapping latencies are benchmarked in `benchmark_cpu.py`.

## Files

- [frames.py](frames.py) — NED/FRD ↔ FLU math, observation builders, action transform, `CameraServo`.
- [occupancy_map.py](occupancy_map.py) — Standalone CPU ray-march global/local occupancy mapper & exploration metrics.
- [policies.py](policies.py) — Unified wrappers for `teacher`, `dagger_r4`, and `bc`.
- [arena.py](arena.py) — Paper-matched enclosed corridor & Fig. 6-style showcase generator with procedural UE4 textures.
- [renderer.py](renderer.py) — 1080p AR chase-view HUD, top-down tactical map, and full-bleed side-by-side MP4 composer.
- [runner.py](runner.py) — 10 Hz lockstep flight loop, paired batch eval harness, and video recorder.
- [probe_airsim.py](probe_airsim.py) / [probe_scale_pid.py](probe_scale_pid.py) — Empirical sensor, sign, scale, and PID calibration probes.
- [benchmark_cpu.py](benchmark_cpu.py) — Single-thread, batch-1 CPU latency & MAC breakdown.
- [plot_results.py](plot_results.py) — Report/presentation figure generator.
