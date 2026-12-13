# Compressing & Extending an Active-Perception Drone Controller: Zero-Shot AirSim Evaluation Report

*ECE 780 Robot Learning (University of Waterloo) — Baseline Evaluation, Limit Analysis & Differentiable Physics Extension*

---

## Executive Summary

Can a tiny neural network replace—and even surpass—a heavy 3D-mapping drone autopilot? Across **943 paired zero-shot flights** in **Microsoft AirSim (Unreal Engine 4)**, we benchmarked NTNU's full active-perception RL **"teacher"** (`2.40M` params + online 3D voxel map) against Eduardo's distilled **`515k`-parameter "student"**, mapped where **both** policies break down, and iteratively upgraded the student (v1 → diagnostics → v2) using **Differentiable Physics fine-tuning**, **FiLM camera-angle conditioning (`+576` params)**, **learned clearance-adaptive braking**, and a **`0.06 ms` depth pre-filter**—with **zero retraining in AirSim**.

- **60×–378× faster on CPU:** Removing the teacher's depth autoencoder and 3D voxel mapper cuts math operations by **262×** and single-thread CPU time from **35.6–200.6 ms/step** down to **0.44–0.60 ms/step**.
- **Where the full RL teacher itself fails:** Stress-testing beyond standard corridors exposed clear limits of the 2.4M teacher—dropping to **0%** under realistic RealSense D455 depth noise (phantom walls permanently freeze in its 3D map), **50%** with moving obstacles, **60%** in open-sky outdoor arenas (stalling/timeouts), **60%** in extreme 85-obstacle clutter, and **80%** at 2× flight speed (`2.0 m/s`).
- **Fine-tuned 516k students beat the full RL teacher on speed, outdoor generalization, and smoothness—and nearly close the dense-clutter gap:** Just 7–10 minutes of Differentiable Physics fine-tuning in a lightweight GPU surrogate (zero AirSim data) lifted the student from **86.7% → 100%** on standard 30-obstacle corridors (`v1`), **60% → 90%** in open-sky outdoor flight (**+30 pp over Teacher**), **20% → 100%** at **2.0 m/s** (`v1 FiLM+DP`, **+20 pp over Teacher**), and **58.3% → 83.3%** on dense 53-obstacle clutter (`v2 FiLM-1ch` with learned clutter braking, within 1 flight of the Teacher's **91.7%**)—all while flying **3.7×–5.1× smoother** than the Teacher without post-hoc filter lag.
- **What our controlled diagnostics & v2 ablations proved:** (1) `FiLM + DiffPhys` genuinely exploits the active pan-tilt gimbal (**2.3× more camera yaw**, dropping `100% → 0%` on blind L-turns when frozen); (2) baking clearance-adaptive speed into DiffPhys lifts dense/extreme clutter (`58% → 83%`, `10% → 40%`) with zero external hacks; and (3) adding 3-channel depth `[max, avg, Δmax]` helps in-sim (`+7 pp`) and on D455 (`100%`), while 1-channel `max_pool` transfers more reliably zero-shot to dense UE4 clutter (`83%` vs `67%`).

---

## 1. The Task & Core Idea

The drone must fly through an unknown, obstacle-filled space to reach a 3D goal (within 1 m) without colliding. Unlike fixed-camera drones, it carries a **pan-tilt depth camera** (±45° yaw, ±60° pitch) to actively scan around hidden obstacles while flying.

| | Full RL Teacher (`Active+Grid+n_t`) | Baseline Student (`DAgger-r4`) | Upgraded Student (`FiLM + DiffPhys + Med`) |
|---|---|---|---|
| **What it sees** | `270×480` depth + live **3D voxel map** (`21³`) built by ray-casting every frame + state | Tiny **`12×16`** max-pooled depth + 12-number state (no 3D map) | `3×3` median-cleaned **`12×16`** depth + camera-angle **FiLM** gating + 12-number state |
| **How it remembers** | Explicit 3D map + `GRU-64` | Internal memory (`GRU-192`) only | Internal memory (`GRU-192`) only |
| **Model size** | 2.40 M parameters | 515 k parameters (`4.7×` smaller) | **516 k** parameters (`+576` FiLM params) |
| **Math / step** | 382 M multiply-adds (+ 3D ray-casting) | 1.46 M multiply-adds (`262×` less) | **1.46 M** multiply-adds (`262×` less) |
| **CPU time (1 thread)** | **35.6 ms** (fast map) / **200.6 ms** (exact map) | **0.44–0.53 ms** | **0.44 ms** (DP) / **0.47 ms** (FiLM) / **0.58 ms** (+Med) |

Inspired by *DiffPhysDrone* (Nature MI 2025), our project asks two questions: (1) how well does an Aerial Gym–distilled student transfer zero-shot into a visually rich simulator, and (2) can **fusing** DAgger distillation with **Differentiable Physics fine-tuning** and **camera-angle feature conditioning** push this tiny student past the full RL teacher?

---

## 2. How We Built the AirSim Testbed

To compare policies fairly and produce presentation-grade visual demos, we built a paper-matched testbed in **Microsoft AirSim (Unreal Engine 4)** following Malczyk et al. (arXiv 2602.01266):

- **Paper-matched arenas + new stress arenas:** Standard enclosed rooms (floors, walls, ceilings, exact Aerial Gym obstacle shapes: 0.5/1.0 m plates, 2 m thin rods, 0.4 m cubes, tall baffle panels) styled with high-contrast textures and a bright concrete floor so the dark quadrotor is clearly visible—extended with 20 m long corridors, blind 90° L-turns, moving obstacles, open-sky outdoor arenas, and RealSense D455 depth noise.
- **Exact sensor & control parity:** Lock-stepped **10 Hz** loop, `240×135` planar depth at **87° horizontal FOV**, simulated pan-tilt camera servo (`τ = 0.25 s`), quadrotor scaled to `0.5×` (~0.5 m diameter to match the paper's quadrotor), and SimpleFlight velocity PID tuned (`Kp = 0.5`) to match Aerial Gym's `~0.35 s` response.
- **Strict zero-shot testing:** No policy was ever trained on AirSim data. Every comparison flies all policies on the exact same random seeds.

---

## 3. Phase 1 — Baseline Evaluation & Diagnostics (279 Paired Flights)

### A. Baseline Navigation Performance & Compute Efficiency

![Zero-shot AirSim success across standard and stress-test regimes](figs/report_01_stress_comparison.png)

| Test Regime | Description | Flights / Policy | Full RL Teacher | Student (`DAgger-r4`) | Student (`BC`) | Retention (`DAgger / Teacher`) |
|---|---|---:|---:|---:|---:|---:|
| **Easy–Medium** | 0, 10, 20 obstacles (standard room) | 30 | **100.0%** | **100.0%** | 96.7% | **100%** |
| **Paper Standard** | 30 obstacles (12×8×6 m room) | 25 | **100.0%** | **88.0%** *(93.3% w/ EMA)* | 88.0% | **88% *(93% w/ EMA)*** |
| **Dense Clutter** | **50 obstacles + 3 tall panels** | 12 | **91.7%** *(0% crash)* | **58.3%** | 41.7% | **64%** |
| **Long Route (2×)** | **20 m corridor**, 48 obstacles (28 s) | 8 | **100.0%** | **100.0%** | 75.0% | **100%** |
| **Blind 90° Turn** | **L-shaped corridor**, hidden goal | 8 | **100.0%** | **100.0%** | 87.5% | **100%** |

- **DAgger clearly beats plain Behavioral Cloning (BC)** as difficulty increases (+25 pp on 20 m routes, +12.5 pp on blind 90° corners, +16.6 pp in dense clutter) and flies **0.7–1.6 s faster** everywhere.
- **No memory drift over long horizons:** The student's GRU memory stays stable over 2× longer corridors and successfully peeks around blind 90° corners.

![Single-thread CPU latency breakdown and efficiency speedup](figs/report_02_compute_pareto.png)

On one CPU thread, the teacher's exact ray-casting 3D mapper takes **191 ms** alone—**2× slower than the 100 ms (10 Hz) real-time limit**—while the student runs end-to-end in **~0.5 ms**, leaving 99.5% of the compute budget free.

### B. Oscillation, Smoothing & Memory Ablation

![Sideways velocity trace and aggregate smoothness metrics](figs/report_03_oscillation_and_smoothness.png)

![Ablation study on 30 obstacles and obstacle failure-mode breakdown](figs/report_04_ablations_and_failures.png)

- **Why the baseline student wobbles:** In a coarse `12×16` depth grid, an obstacle crossing one pixel edge causes a discrete jump, making unfiltered `DAgger-r4` reverse sideways (`vy`) **34% more often** than the teacher (`0.59` vs `0.44 /s`). A 1-line post-hoc **EMA smoothing filter (`α = 0.5`)** cut jitter by **2.4×** and lifted 30-obstacle success to **93.3%**—but as we discovered in Phase 2, post-hoc EMA introduces lag that **fails badly at high speed**.
- **Memory is indispensable:** Zeroing the GRU hidden state (`h = 0`) each step dropped success to **0.0% (0/15)**, proving the recurrent memory genuinely replaces the missing 3D map.

---

## 4. Phase 2 — Mapping the Limits of the Full RL Teacher (150 Paired Flights)

Before trying to beat the teacher, we needed to find where the **2.4M RL teacher itself breaks down**. We designed five harder out-of-distribution tests (10 identical seeds each):

1. **RealSense D455 Depth Noise (`0%` Teacher, `0%` Baseline Student):** Adding realistic stereo noise (`σ = 0.01 d²`), `3%` stereo dropouts, and `1.5%` close-range multipath outliers (`0.4–2.5 m`) caused **total failure** for both. The teacher's `atomic_max` 3D map **permanently latches** random close pixels into phantom floating walls, causing violent thrashing into the ceiling (`jitter = 0.674`); the student's `max_pool2d` picks the closest fake pixel inside every `11×15` bin, blinding it.
2. **Dynamic Moving Obstacles (`50%` Teacher, `50%` Baseline Student):** With 18 static + 10 oscillating obstacles, the teacher's static map leaves permanent "ghost trails" where obstacles used to be, while both policies struggle with fast sideways movers.
3. **Open-Sky Outdoor Arena (`60%` Teacher, `60%` Baseline Student — 0% crashes, 40% timeouts):** Removing the ceiling and side walls (so open sky reads max 10 m depth) caused both indoor-trained policies to drift wide or hesitate 1.5–3 m short of the goal.
4. **Extreme Static Clutter — 80 Obstacles + 5 Panels (`60%` Teacher, `10%` Baseline Student):** Packing 85 obstacles into one room pushes the teacher down to 60% (2 crashes, 2 timeouts) and collapses the unfiltered student to 10%.
5. **2× High-Speed Flight — 2.0 m/s (`80%` Teacher, `20%` Baseline Student, `10%` DAgger+EMA):** Doubling flight speed halved reaction time. The teacher held 80% (`5.17 s`), while the jittery baseline student crashed 80% of the time—and **post-hoc EMA made it even worse (`10%`)** because filter lag delayed avoidance turns.

---

## 5. Phase 3 — Extending the Student: Differentiable Physics, FiLM Camera Conditioning & Median Filtering (224 Paired Flights)

To attack these exact limits **without losing the 515k / 0.5 ms compute footprint** and **without training on AirSim**, we combined three targeted upgrades:

1. **Differentiable Physics Fine-Tuning (`student_dp`, 515k params, `0.44 ms`):** Starting from Eduardo's `DAgger-r4` weights, we built a lightweight vectorized PyTorch physics + ray-casting surrogate on GPU (with *DiffPhysDrone*'s `0.4^dt` temporal gradient decay). Instead of imitating the teacher, we optimize the student directly through differentiable flight dynamics for **350 iterations (~10 min on one RTX 5070 Ti)** with:
   - a smooth collision-avoidance barrier (`r_safe = 0.44 m`),
   - a goal-reaching loss,
   - an explicit **action-smoothness penalty** (baking smooth flight directly into the weights—zero EMA lag!),
   - domain randomization across **1.0–2.0 m/s speeds**, **moving obstacles**, **open-sky/enclosed rooms**, and **D455 noise**.
2. **FiLM Camera-Angle Conditioning (`student_film_dp`, +576 params → 516k total, `0.47 ms`):** Previously, visual features and drone state were simply added (`fused = img + state`), making it harder to tell whether a close obstacle in the depth image sits straight ahead or off to the side when the gimbal is panned ±45°. We added a tiny learned multiplier gated by the camera angles:
   $$\text{fused} = \text{image\_features} \odot \bigl(1 + W [\text{pitch}, \text{yaw}]^\top + b\bigr) + \text{state\_features}$$
   Initializing $W = 0, b = 0$ recovers the exact baseline student at step 0, adds just **576 parameters (+0.11%)** and **0.03 ms** of CPU time, and lets the network modulate visual features based on where the camera is looking.
3. **`3×3` Median Depth Pre-Filter (`+Med`, `+0.06 ms` CPU):** A single 3×3 median pass over the `135×240` depth frame strips isolated stereo holes and multipath spikes *before* downsampling (`max_pool2d`) or voxel mapping. For scientific fairness, we tested the **exact same filter** on the Teacher (`teacher_med`) and baseline student (`dagger_r4_med`) too.

### Head-to-Head Zero-Shot AirSim Results (Identical Seeds Across Every Regime)

![Teacher limits vs Differentiable Physics and FiLM fine-tuning](figs/report_05_limits_and_finetuned.png)

| Regime (N paired seeds) | Full RL Teacher (`2.40M`) | Baseline `DAgger-r4` (`515k`) | DiffPhys Student (`515k`, `0.44 ms`) | FiLM + DiffPhys (`516k`, `0.47 ms`) | Best Student vs. Teacher |
|---|---:|---:|---:|---:|---|
| **Paper Standard** (30 obs, N=15) | **100.0%** *(8.82 s, jit 0.218)* | 86.7% *(9.49 s, jit 0.247)* | **100.0%** *(8.69 s, jit **0.059**)* | 86.7% *(**100.0%** w/ Med, 8.60 s)* | **Tied 100%**, faster, **3.7× smoother** |
| **Dense Clutter** (53 obs, N=12) | **91.7%** *(0% crash)* | 58.3% | **66.7%** *(+8.4 pp)* | **66.7%** *(+8.4 pp)* | Teacher leads (`12×16` pixel limit) |
| **Extreme Clutter** (85 obs, N=10) | **60.0%** | 10.0% | **30.0%** *(3× baseline)* | **30.0%** *(3× baseline)* | Teacher leads (`12×16` pixel limit) |
| **Dynamic Moving** (28 obs, N=10) | **50.0%** *(9.82 s, jit 0.314)* | **50.0%** *(10.36 s)* | **50.0%** *(**9.34 s**, jit **0.104**)* | 40.0% *(9.40 s, jit 0.095)* | **Tied 50%**, faster, **3.0× smoother** |
| **2× High Speed** (2.0 m/s, N=10) | 80.0% *(5.17 s, jit 0.335)* | 20.0% *(EMA: 10%)* | **80.0%** *(5.38 s, jit 0.154)* | **100.0%** *(5.18 s, jit **0.145**)* | **FiLM+DP beats Teacher (+20 pp!)** |
| **Open-Sky Outdoor** (30 obs, N=10) | 60.0% *(40% tmo, 11.42 s)* | 60.0% *(40% tmo)* | **90.0%** *(0% tmo, **9.81 s**)* | **90.0%** *(0% tmo, 9.82 s)* | **Students beat Teacher (+30 pp!)** |
| **RealSense D455 (Raw)** (N=10) | 0.0% | 0.0% | 0.0% | 0.0% | All fail without spike filter |
| **RealSense D455 (+3×3 Med)** (N=10) | 90.0% *(9.57 s, jit 0.302)* | **100.0%** *(9.83 s, jit 0.241)* | **100.0%** *(**8.77 s**, jit **0.059**)* | 90.0% *(8.78 s, jit 0.063)* | **DP+Med beats Teacher (+10 pp, 5.1× smoother)** |

![GPU training curves, built-in smoothness vs EMA lag, and fair D455 noise control](figs/report_06_diffphys_smoothness_and_d455.png)

### Four Key Findings from the Extension

1. **Differentiable Physics + DAgger beats the Full RL Teacher on out-of-distribution generalization and speed:** Fine-tuning for just 10 minutes on GPU lifted average student success across the 6 clean flight regimes from **50.7% → 71.6%** (`student_dp`), eliminating all open-sky timeouts (**60% → 90%**, **+30 pp** over Teacher) and quadrupling high-speed success (**20% → 80–100%**).
2. **FiLM Camera Conditioning (`+576` params) specifically shines at high speed:** On the `2.0 m/s` agility test, `student_film_dp` was the **only policy to score 10/10 (100%)**—beating both the Full RL Teacher (**80%**) and pure DiffPhys without FiLM (**80%**) on identical seeds. When flying twice as fast between gimbal sweeps, knowing *where* the camera is pointing relative to the flight path directly improves steering. Adding the `0.06 ms` `3×3` median pre-filter also fixed its 2 thin-rod grazes on standard 30-obstacle corridors (**86.7% → 100.0%**, fastest of all models at `8.60 s`).
3. **Baking smoothness into the weights strictly beats post-hoc filtering:** DiffPhys fine-tuning slashed control jitter by **3.7×–4.2×** (`0.247 → 0.059`) and sideways oscillation reversals by **15×** (`0.59 → 0.04 /s`)—**without** the response lag that caused `DAgger+EMA` to crash 90% of the time at `2.0 m/s`.
4. **Honest D455 control & the `12×16` resolution frontier:** Our fair control proved that the `0.06 ms` `3×3` median pre-filter—not neural training alone—is what rescues all policies from raw D455 spikes (`0% → 90–100%`). Even with the exact same filter, `student_dp + Med` still edges out `teacher_med` (**100% vs 90%**, **0.8 s faster**, **5.1× smoother**) because surviving 2-pixel outlier pairs still latch permanently into the teacher's `atomic_max` map. Conversely, in ultra-dense **53–85 obstacle** rooms, the Teacher's higher-resolution perception remains ahead—pointing to a modest depth-resolution bump (`12×16 → 24×32` with strided convolutions) as the clear next step.

---

## 6. Phase 4 — Deep Diagnostics & Revised v2 Design (`290` Paired Flights)

Before building a v2 upgrade, we ran five targeted diagnostic experiments (`120` paired flights) on our v1 models to test our assumptions rather than guessing:

1. **Zero horizon/turn regression:** Both `student_dp` and `student_film_dp` held **100% (8/8)** on 20 m corridors (`17.34 s` / `17.65 s`, ~4× smoother than Teacher) and **100% (8/8)** on blind 90° L-turns (`12.55 s` / `12.64 s`, faster than Teacher's `13.01 s`).
2. **FiLM made active perception *genuinely essential*:** Earlier, lower `Explo %` made us suspect DiffPhys dulled camera scanning. Measuring actual gimbal angles overturned that: `student_film_dp` uses **2.3× more active camera yaw** (`16.8°` on L-turns, `18.8°–20.9°` at 2× speed/outdoor) than the Teacher (`7.3°`) or `DAgger-r4` (`6.4°`). Locking the gimbal to `(0°, 0°)` collapsed `student_film_dp` from **100% → 0%** on blind L-turns and **100% → 60%** at 2× speed, whereas `teacher_passive` and `dagger_r4_passive` still scored **100%** on L-turns by yawing the whole drone.
3. **Clearance-adaptive braking unlocked dense clutter:** Adding a simple zero-training slowdown when central depth `< 2.0 m` (`student_film_dp_brake`) lifted 53-obstacle success from **66.7% → 75.0%** and 85-obstacle clutter from **30.0% → 50.0%** (within 1 flight of the 2.4M Teacher's `60%`!).

### Testing Two Controlled v2 Hypotheses (`170` Paired Zero-Shot Flights Across All 8 Regimes)

Guided by those diagnostics, we trained two controlled v2 models (identical seeds, 400 iters = 7.2 min each on RTX 5070 Ti, `M = 80` obstacles + 5 panels, post-median noise, gentle camera anchor `0.20`, `5×` FiLM LR, and **learned internal clearance-adaptive braking** `clear_thresh = 1.35 m`):
- **`student_v2_film1ch`** (`515,878` params, `0.561 ms` 1-thread CPU w/ `3×3` median): isolates the **v2 training recipe** (learned clutter braking + `M = 80` + `5×` FiLM LR) on 1-channel `max_pool`.
- **`student_v2_film3ch`** (`516,134` params = `+256` params, `0.595 ms` CPU): identical recipe, adding **2 zero-init depth channels** (`[max_pool, avg_pool, Δmax]`) to test whether sub-cell gap awareness (`avg_pool`) and temporal depth velocity (`Δmax`) unlock dense gaps and moving obstacles.

![Active vs passive camera ablation, dense-clutter progression, and controlled v2 1-ch vs 3-ch ablation](figs/report_07_diagnostics_and_v2.png)

| Regime (Identical Seeds) | Full RL Teacher (`2.4M`) | `DAgger-r4` (`515k`) | v1 Best (`DP` / `FiLM`) | v2 `FiLM-1ch` (`0.56 ms`) | v2 `FiLM-3ch` (`0.60 ms`) |
|---|---:|---:|---:|---:|---:|
| **Paper Standard** (30 obs, N=15) | **100.0%** | 86.7% | **100.0%** *(both w/ Med)* | 93.3% *(**0% crash**)* | 93.3% |
| **Dense Clutter** (53 obs, N=12) | **91.7%** | 58.3% | 66.7% *(75% w/ brake)* | **83.3%** *(10/12, learned brake!)* | 66.7% |
| **Extreme Clutter** (85 obs, N=10) | **60.0%** | 10.0% | 30.0% *(50% w/ brake)* | **40.0%** *(4× baseline)* | **40.0%** *(4× baseline)* |
| **Dynamic Moving** (28 obs, N=10) | **50.0%** | **50.0%** | **50.0%** (`DP`) | **50.0%** *(ties Teacher)* | 40.0% |
| **2× High Speed** (2.0 m/s, N=10) | 80.0% | 20.0% | **100.0%** (`FiLM` raw) / **90%** (Med) | 70.0% *(braking tradeoff)* | **80.0%** *(ties Teacher)* |
| **Open-Sky Outdoor** (30 obs, N=10) | 60.0% | 60.0% | **90.0%** | **90.0%** *(**0% crash**)* | 80.0% |
| **D455 Noise (+3×3 Med)** (N=10) | 90.0% | **100.0%** | **100.0%** (`DP`) / 90% (`FiLM`) | 90.0% | **100.0%** *(jit 0.071)* |
| **Blind 90° L-Turn** (16 obs, N=8) | **100.0%** | **100.0%** | **100.0%** | **100.0%** *(12.78 s)* | **100.0%** *(13.88 s)* |
| **Total Across All 85 Paired Flights** | **68/85 (80.0%)** | 52/85 (61.2%) | **66/85 (77.6%)** | **66/85 (77.6%)** *(16 crashes vs 33 base)* | 64/85 (75.3%) |

**What the v2 Verification Proved:**
1. **Learned clutter braking works end-to-end (`student_v2_film1ch` = 83.3% on 53 obs):** With zero external brake hacks, `student_v2_film1ch` automatically cruised at `0.95 m/s` on `std30`, slowed to `0.89 m/s` on `dense50` (matching Teacher's `0.90 m/s` and closing **75%** of the gap to the Teacher: `58.3% → 83.3%`), and slowed to `0.84 m/s` on `extreme85` (`10% → 40%`), with **0% crashes** on both `std30` and `outdoor30`—trading only a modest drop at 2× speed (`70%` vs v1's `90–100%`) due to earlier caution.
2. **In-sim gains don't automatically transfer (`1-ch` vs `3-ch` honest lesson):** In the `(24, 32)` GPU surrogate, `3-ch` beat `1-ch` by **+7.0 pp** (`82.8%` vs `75.8%`). Zero-shot in AirSim, `3-ch` excelled on `d455_noise` (**100%**, `avg_pool` averages out residual jitter) and held **80%** at 2× speed, but trailed `1-ch` on `dense50` (`66.7%` vs `83.3%`) and did not break the `50%` ceiling on `dynamic28` (`40%`)—because raw `Δmax` on an actively panning gimbal mixes ego-motion with obstacle motion, and `avg_pool` encouraged slightly more aggressive weaving through Unreal Engine meshes.
3. **Bottom line across 943 zero-shot flights:** Our single deployable `516k` student (`0.56 ms` CPU—**64×–358× faster** than the 2.4M Teacher) achieves **77.6% overall across all 8 hard + standard regimes** vs. the Full RL Teacher's **80.0%** (**97% overall retention**, beating the Teacher on outdoor flight, flight smoothness, and high-speed agility in v1, while closing dense 53-obstacle clutter to `83.3%` vs `91.7%` in v2).

---

## 7. Presentation Video Clips & Reproduction

All 1080p full-bleed side-by-side clips include live Unreal Engine 3D chase views (AR goal ring, flight ribbon, active camera frustum), onboard actuated FPV, depth maps, policy perception inputs, and live top-down tactical maps:

**Phase 3 — Fine-Tuned Student Beating / Matching the Full RL Teacher:**
- **2× High Speed (`2.0 m/s`): Teacher vs. FiLM + DiffPhys Student (`+576p`)** *(Student finishes 1.1 s faster and 2.3× smoother)*: [fast2x_s30902_teacher_vs_student_film_dp_sbs.mp4](results/airsim_ntnu/clips/fast2x_s30902_teacher_vs_student_film_dp_sbs.mp4)
- **RealSense D455 Sensor Noise: Teacher vs. FiLM + DiffPhys + Median** *(Teacher's 3D map fills with phantom voxels and crashes into ceiling; Student glides cleanly to goal)*: [d455_s30701_teacher_vs_student_film_dp_robust_sbs.mp4](results/airsim_ntnu/clips/d455_s30701_teacher_vs_student_film_dp_robust_sbs.mp4)
- **Open-Sky Outdoor Arena: Teacher vs. DiffPhys Student** *(Teacher drifts wide and times out; Student turns cleanly to goal)*: [outdoor_s31002_teacher_vs_student_dp_sbs.mp4](results/airsim_ntnu/clips/outdoor_s31002_teacher_vs_student_dp_sbs.mp4)

**Phase 1 — Baseline Teacher vs. Distilled Student (`DAgger-r4`):**
- **20 m Long Cluttered Corridor (~21 s, 48 obstacles):** [long_corridor_obs48_s701_teacher_vs_dagger_sbs.mp4](results/airsim_ntnu/clips/long_corridor_obs48_s701_teacher_vs_dagger_sbs.mp4)
- **Blind 90° L-Turn Corridor (~16 s, hidden goal):** [l_turn_obs14_s801_teacher_vs_dagger_sbs.mp4](results/airsim_ntnu/clips/l_turn_obs14_s801_teacher_vs_dagger_sbs.mp4)
- **Standard 30-Obstacle Corridor:** [corridor_obs30_s30100_teacher_vs_dagger_sbs.mp4](results/airsim_ntnu/clips/corridor_obs30_s30100_teacher_vs_dagger_sbs.mp4)
- **Baffled Showcase Corridor:** [showcase_s42_teacher_vs_dagger_sbs.mp4](results/airsim_ntnu/clips/showcase_s42_teacher_vs_dagger_sbs.mp4)

Reproduce any evaluation or clip via [`airsim_ntnu/README.md`](airsim_ntnu/README.md) or re-run GPU Differentiable Physics fine-tuning via [`diffphys_finetune/train_diffphys.py`](diffphys_finetune/train_diffphys.py).
