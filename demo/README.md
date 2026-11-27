# AirSim demo: DiffPhysDrone policies flying an unseen simulator

The policies trained in Stage 0 fly through a random forest of poles, spheres and boxes in Microsoft AirSim. They get the same inputs as in training: a 16×12 depth image, body velocity, goal direction, up vector and margin. They aren't fine-tuned for AirSim.

## Run it

```powershell
pwsh demo\run_demo.ps1
```

This does three things:
1. Starts `Blocks.exe` with [airsim_settings.json](airsim_settings.json). The AirSim GUI is a chase camera, with the depth view in the bottom-left and the FPV camera in the bottom-right.
2. Waits for the AirSim API.
3. Opens the **policy view** window (resizable, always on top, top-right of the screen). It shows:
   - a third-person chase camera (an AirSim external camera that follows the drone, display only);
   - the drone's FPV camera;
   - the 64×48 depth image;
   - the 16×12 network input.

Add `-Autostart` to fly one A-vs-B comparison as soon as it opens.

**Type keys into the policy view window, or into the demo's terminal. Not into the AirSim window:** AirSim has its own keys there (`1`/`2`/`3` toggle its camera insets, `F1` help).

The keys:

| key | |
|---|---|
| `1` `2` `3` | policy: **A0** = run A seed 0 (temporal gradient decay), **A1** = run A seed 1, **B** = vanilla BPTT (α = 0) |
| `+` / `-` | target speed ±1 m/s. Training range is 3–13. This also rebuilds the course, whose length scales with speed like in training. |
| `]` / `[` | obstacle density ×1.25 / ×0.8 |
| `SPACE` | fly the selected policy |
| `c` | compare A0 vs B on the same course. Trails are drawn afterwards: A blue, B orange, A1 green. |
| `t` | swap the big panel between the third-person chase camera and the drone's FPV camera (works mid-flight) |
| `m` | cycle the policy's safety-margin input: 0.1 → 0.2 → 0.25 → 0.3 m (training range 0.1–0.3). AirSim's quad is larger than the training sim's assumed radius, so 0.3 may avoid clipping obstacles. |
| `n` | new random course |
| `v` | record the policy view to `demo/out/*.mp4` |
| `q` | quit |

**Things to try:**
- Press `c` at 7–10 m/s. B is slower off the line and usually takes longer to reach the goal than A.
- Push the speed to 11–13 m/s and the density to ×1.5 to find where A starts to clip obstacles.
- Push the speed past 13 m/s, outside the training range.

**Getting the files:**
- **Blocks:** download `Blocks.zip` from [AirSim v1.8.1-windows](https://github.com/microsoft/AirSim/releases/tag/v1.8.1-windows) (259 MB) and unzip it to `%USERPROFILE%\AirSimEnvs\`. Or pass `-Blocks <path to Blocks.exe>`.
- **Python venv:** created on first run with Python 3.9. The `airsim` client needs `tornado` 4.x, which doesn't import on Python 3.10+.

## How it works

See [airsim_demo.py](airsim_demo.py).

**Courses:**
- Generated like the DiffPhysDrone training worlds, on open ground east of the Blocks map (x > 85 m).
- Course length is 8·(v − 0.5) m.
- Obstacles: poles r 0.1–0.45 m, spheres r 0.4–0.6 m, boxes, ground blocks.

**Control loop (lock-stepped):**
1. The sim is paused while the policy computes.
2. The policy's acceleration command goes out as `moveByRollPitchYawThrottle`.
3. The sim advances 1/15 s with `simContinueForTime`.

This makes the result independent of PC speed. The demo runs at about 0.7× real time.

**Control conversion:**
- Follows the authors' own AirSim evaluation script (from their v1.0 release). AirSim's RPYT API takes pitch and yaw negated relative to NED Euler angles; this was checked with [probe_controls.py](probe_controls.py).
- Hover throttle: 0.594, measured.

**Episode outcomes:**
- **Goal:** within 2 m of the goal. The policy was never trained to stop on a point, so it often overshoots and loops back.
- **Crash:** any collision.
- **Timeout:** 3× the nominal flight time + 8 s.

**Debug-line gotcha:** AirSim renders debug lines (trajectory trails, goal markers) into the depth camera. So all markers are cleared before every flight, and trails are only drawn once a flight ends.

**Batch evaluation** (results in [../RESULTS.md](../RESULTS.md) §4):

```powershell
demo\.venv\Scripts\python.exe demo\airsim_demo.py --save_frames --batch "speeds=4,7,10;seeds=1,2,3,4,5;policies=A0,A1,B"
demo\.venv\Scripts\python.exe demo\summarize_batch.py demo\out\batch_*.json
demo\.venv\Scripts\python.exe demo\airsim_demo.py --show demo\out\course_s1_v7_d1.json   # re-spawn a course with its trails
```
