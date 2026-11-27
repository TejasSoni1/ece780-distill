# Stage 0 results: reproducing DiffPhysDrone's single-agent training, and flying it in AirSim

*ECE780 project, 2026-11-27. Code and data: this repo. Paper: Zhang, Hu, Song, Zou, Lin, "Learning vision-based agile flight via differentiable physics", Nature Machine Intelligence 7, 954–966 (2025).*

## TL;DR

- **The paper's central training result reproduces qualitatively.** We trained the authors' released single-agent config on an RTX 5070 Ti (WSL2, PyTorch 2.8, CUDA 12.8).
  - Training with temporal gradient decay (**A**, α ≈ 0.92 s⁻¹) learns fast and keeps improving to −1.91 reward (negative training loss) at the paper's 4.8×10⁸-step budget.
  - Vanilla BPTT (**B**, α = 0) plateaus about 2 reward lower at equal sample count (−4.39 vs −2.35 at 1.9×10⁸ steps).
  - Two seeds of A agree to 0.001.
- **What B learned instead.** It didn't diverge. It learned a slower, more cautious policy: on 2,048 held-out worlds it flies at 4.5 m/s vs A's 6.0 m/s, makes 40% less progress toward the goal, and collides slightly less (97% vs 93–94% collision-free).
- **Zero-shot transfer to a different simulator.** The trained policies fly in Microsoft AirSim (Unreal Engine 4, SimpleFlight attitude controller) with no fine-tuning, through random pole/sphere/box forests in the style of the training worlds.
  - **At 4 m/s:** 14/15 runs reach the goal.
  - **At 7–10 m/s, speed:** the decayed-gradient policy is faster. A0 reaches the goal 5–32% sooner than B on every course both complete.
  - **At 7–10 m/s, crashes:** both crash more than in training: A0 7/10, A1 3/10, B 7/10 successes. Most crashes are grazing hits on spheres or boxes at flight height; AirSim's quad is larger than the drone radius the policy was trained around.
- **Absolute numbers aren't comparable to the paper's.** Our training loss passed the paper's −5.15 reference line within ~2×10⁷ steps because the logged quantity differs (§5). So the comparisons are about the shape of the curves, the A–B gap and the flight behavior.
- **Interactive demo:** run `pwsh demo\run_demo.ps1` (AirSim GUI + policy-view window; switch policies, speed and obstacle density live). See [demo/README.md](demo/README.md).

| | |
|---|---|
| ![AirSim GUI during a flight](figs/airsim_gui_inflight.png) | ![policy view](figs/airsim_policy_view.png) |
| AirSim Blocks, policy A flying a random forest. Bottom-left: AirSim depth view; bottom-right: FPV camera. | Demo's policy view: FPV, the 64×48 depth image the policy receives, and the 16×12 max-pooled network input. |

---

## 1. Setup

| | |
|---|---|
| Code | `az40/DiffPhysDrone` @ `master` (authors' code `2719361`) + PyTorch 2.8 `scalar_type()` compat fix + bookkeeping-only patches (seeding, checkpoints, CSV metrics): [third_party/diffphysdrone_patches/](third_party/diffphysdrone_patches/). No change to model, loss, simulator or optimizer. |
| Config | `configs/single_agent.args` as released: batch 64 worlds × 150 steps (10 s at 15 Hz), 50k iterations = **4.8×10⁸ sim steps**, AdamW lr 1e-3 cosine → 1e-5, target speeds 3–13 m/s (`--speed_mtp 4`), 79° FOV depth camera pitched up 20°. |
| Runs | **A_seed0**, **A_seed1**: `grad_decay 0.4` (code multiplies ∂x_{t+1}/∂x_t by 0.4^Δt, i.e. α = −ln 0.4 ≈ 0.92 s⁻¹). **B_bptt_seed0**: `grad_decay 1.0` (α = 0, vanilla BPTT), stopped at 20k iterations (1.9×10⁸ steps) with the same cosine schedule. |
| Hardware | RTX 5070 Ti (sm_120) under WSL2 Ubuntu 24.04; 3.8 it/s (36k sim steps/s), 3.7 h per 50k-iteration run, 0.56 GB VRAM. |
| Policy | DiffPhysDrone CNN+GRU (517k params, 1.5 MMAC): 16×12 inverted-depth image + [body velocity, target velocity, up vector, margin] → acceleration and velocity estimate. |

Known code-vs-paper differences (left as released, see [MORNING_REPORT §2](MORNING_REPORT.md)):
- obstacle-avoidance weight 3.0 (paper 2);
- collision term scaled by approach speed;
- an extra velocity-prediction MSE term;
- a ground-height penalty always added at weight 1 (a `+` that should be `*`);
- quadratic drag disabled;
- first convolution has stride 2.

## 2. Training curves (Fig. 6b/6c analogue)

![reward curves](figs/stage0_reward_curves.png)

| run | sim steps | reward @ 1.9×10⁸ | final reward (last 1k it) | train-batch collision-free | avg speed |
|---|---|---|---|---|---|
| A_seed0 (α ≈ 0.92) | 4.8×10⁸ | −2.35 | **−1.911** | 0.937 | 6.27 m/s |
| A_seed1 (α ≈ 0.92) | 4.8×10⁸ | −2.38 | **−1.911** | 0.937 | 6.29 m/s |
| B (α = 0, BPTT) | 1.9×10⁸ | **−4.39** | n/a (stopped) | 0.967 | 4.78 m/s |

Where B loses (loss terms at 20k iterations, A vs B):
- **Speed tracking** accounts for almost all of the gap: `loss_v` 1.54 vs 3.76 and `loss_speed` 1.92 vs 4.27.
- **Jerk** is higher for B: 114 vs 131.
- **Obstacle terms** are *lower* for B (0.094 vs 0.050). B has traded speed for clearance.

The decayed-gradient objective lets the policy learn to go fast without the long-horizon gradient blowing up. Without decay the optimizer settles for a timid policy. A NaN/divergence never occurred (the code has no gradient clipping, and 150 steps at 15 Hz is apparently short enough).

## 3. Held-out evaluation in the training simulator

[`scripts/eval_diffphys.py`](scripts/eval_diffphys.py) runs each policy on the **same 2,048 unseen random worlds** (seeds ≥ 10000; training used 0/1), with identical starts, goals, wind and dynamics noise. Gradients are off. The commanded velocity is recomputed toward the true goal each step, as in deployment.

| policy | collision-free (95% CI) | avg speed | speed-tracking error | progress to goal in 10 s | collision-free @ v_max 3–5 / 5–8 / 8–13 m/s |
|---|---|---|---|---|---|
| A_seed0 | 0.937 (0.925–0.946) | 5.97 m/s | 2.41 m/s | 0.86 | 0.963 / 0.969 / 0.907 |
| A_seed1 | 0.932 (0.920–0.942) | 5.98 m/s | 2.39 m/s | 0.86 | 0.955 / 0.951 / 0.911 |
| B (BPTT) | 0.973 (0.965–0.979) | 4.45 m/s | 4.94 m/s | 0.51 | 0.971 / 0.984 / 0.967 |

(With the training-time "yaw drift" perturbation of the commanded direction the numbers are similar: A 0.94 at 6.4 m/s, B 0.98 at 4.8 m/s. See `results/diffphys_eval_yawdrift/`.)

![eval vs speed](figs/diffphys_eval_vs_speed.png)

- **Speed.** A tracks the commanded speed much better at every speed: an 8.6 m/s average over the whole 10 s rollout, including acceleration and slowing near the goal, when told 12.4. B stays below 6 m/s even when told to fly 12.
- **Collisions.** A's collision-free rate drops at the highest speeds (0.86 at 12–13 m/s). B's barely moves because it never actually flies fast.

![top-down](figs/diffphys_eval_topdown.png)

Same world for both policies in each panel (■ = position at 10 s). Lines behind the start point are real: each world starts with ~1 m/s random wind. A counters it within ~0.5 s. B drifts with it for 2–3 s (7.7 m backwards in world 41) before accelerating toward the goal. In windless AirSim, B doesn't drift but is still slower off the line (§4).

![depth strip](figs/diffphys_depth_strip.png)

The policy's entire view of the world is a 16×12 image of inverted depth (bottom row): obstacles are bright, free space is dark.

## 4. Zero-shot flight in AirSim (unseen simulator)

**Setup.** [`demo/airsim_demo.py`](demo/airsim_demo.py) flies the trained checkpoints in Microsoft AirSim 1.8.1 (Windows "Blocks" build):
- **Camera:** a 64×48 `DepthPlanar` image with the same 79° FOV and +20° camera pitch as training, max-pooled 4×4 to 16×12.
- **Observation:** the same 10-D state as training, with `margin` = 0.25 m (training draws 0.1–0.3).
- **Control:** at 15 Hz *simulated* time, lock-stepped with `simContinueForTime`. The acceleration setpoint is converted to roll/pitch/yaw/throttle exactly as in the authors' own AirSim evaluation code (`swarm/eval.py` from their v1.0 release). The attitude-controller gains are set to the authors' PX4-like values, and the hover throttle is measured as 0.594.
- **Courses:** random forests on open ground, generated like the training worlds:
  - course length 8·(v−0.5) m;
  - poles r 0.1–0.45 m, spheres r 0.4–0.6 m, floating boxes and ground blocks;
  - ~0.046 obstacles/m².
- **Episode outcomes:** success = within 2 m of the goal without any collision. Any contact (obstacle or ground) is a crash. Timeout = 3× the nominal flight time + 8 s.

This is close to the paper's AirSim protocol (Fig. 5b,c: target speeds 4/7/10/13/22 m/s, 10 starts per environment, success = reach a 5 m goal radius without crashing). Ours uses a tighter goal radius and Blocks instead of their urban/factory maps.

**Results:** 15 random courses (target 4 / 7 / 10 m/s × seeds 1–5, 30–76 m long, 25–83 obstacles), each flown by all three policies. Raw data: [results/airsim/](results/airsim/).

| policy | 4 m/s | 7 m/s | 10 m/s | **all** (95% CI) | crashes | avg speed (all runs) | avg speed @ 10 m/s | time to goal @ 10 m/s (successes) |
|---|---|---|---|---|---|---|---|---|
| A0 (decay, seed 0) | 5/5 | 4/5 | 3/5 | **12/15** (0.55–0.93) | 3 | 5.8 m/s | 7.5 m/s | 9.8 s |
| A1 (decay, seed 1) | 5/5 | 2/5 | 1/5 | **8/15** (0.30–0.75) | 7 | 5.8 m/s | 7.5 m/s | 8.4 s |
| B (BPTT) | 4/5 | 5/5 | 2/5 | **11/15** (0.48–0.89) | 4 | 5.3 m/s | 6.6 m/s | 14.0 s |

**Readings:**
- **Speed (the A/B difference carries over).** On the 6 courses at 7–10 m/s where both A0 and B reached the goal, A0 was faster every time: 8.0 vs 9.5 s, 8.0 vs 8.8, 7.9 vs 8.3, 8.1 vs 8.6, 12.3 vs 18.1 and 8.6 vs 10.0. At 4 m/s all policies fly the same way, because the target speed is low enough that B tracks it too. B is consistently slower off the line: 0.9–1.3 m covered in the first second, vs 1.1–2.6 m for A. There's no wind in AirSim, so the backward drift seen in the training sim doesn't occur.
- **Success rates are not distinguishable at this sample size,** and A doesn't dominate. The AirSim success rates are well below the in-sim collision-free rates (0.93–0.97). The paper reports ≥ 90% at these speeds in AirSim. Our crash breakdown ([demo/crash_analysis.py](demo/crash_analysis.py)) has a clear signature:
  - 12 of 14 crashes are near-misses: the obstacle center was 0.35–1.2 m from the drone's center at contact.
  - 8 of 14 are on spheres or boxes at flight height, 4 on poles and 2 on ground blocks.
  - Training treats the drone as a sphere of radius 0.10–0.15 m plus a 0.1–0.3 m margin. AirSim's default quad reaches about 0.35 m to the prop tips, and any mesh contact counts.
  - **Hypothesis (untested):** a larger `margin` input (try `m` in the demo), a smaller vehicle, or matching the authors' faster attitude gains would close much of the gap.
- **The two A seeds behave differently out of distribution** (12/15 vs 8/15). A1 crashes early, at 2.4–3.9 s, on 5 courses. Their in-sim statistics are indistinguishable (0.937 vs 0.932 collision-free on 2,048 worlds). So matching in-distribution metrics don't guarantee matching transfer robustness. That's worth keeping in mind for the student-distillation work, though with n = 15 the CIs still overlap.

![AirSim top-down](figs/airsim_topdown.png)

Top: all three policies succeed, and A is faster. Middle: A0 reaches the goal in 12.3 s, B overshoots and loops for 18.1 s, and A1 clips a sphere at 3.5 s. Bottom: both A seeds clip the same sphere near the goal (slowing to about 3 m/s at contact), while B takes a slightly different line and gets through.

## 5. Comparison with the paper

| claim in the paper | paper | ours | verdict |
|---|---|---|---|
| Diff-physics + GRU learns fast; reward plateaus within the 4.8×10⁸-step budget (Fig. 6b) | Diff+GRU ≈ −5.15 (text: "stable convergence to a superior reward of −5.63"); PPO+GRU ≈ −5.92 | Rises in < 2×10⁷ steps, then slowly improves to −1.91 | **Shape reproduces.** Absolute level isn't comparable: the logged loss differs from what Fig. 6b plots (extra velocity-MSE term, ground-penalty bug, different coefficients). We didn't re-run PPO. |
| Gradient decay (α from 0.25 to 4) substantially beats vanilla BPTT (Fig. 6c) | BPTT far below every α ≠ 0 | α ≈ 0.92 beats α = 0 by ≈ 2.0 reward at equal steps; A tracks speed 2× better | **Reproduces.** Our BPTT run didn't diverge; it converged to a slow, cautious policy. |
| High success at high speed in sim (e.g. "90 % above 10 m/s", Fig. 5) | ~90–100 % at 4–10 m/s | Training sim: 0.96 / 0.97 / 0.91 collision-free at 3–5 / 5–8 / 8–13 m/s (2,048 worlds). AirSim: 14/15 at 4 m/s, 7/10 (A0) at 7–10 m/s | **In-sim: consistent. AirSim: lower than the paper** at 7–10 m/s. Likely causes: vehicle-size mismatch, our stricter any-contact criterion with a 2 m goal radius (paper: 5 m), default SimpleFlight in Blocks rather than their maps and setup. |
| Policies transfer zero-shot to other simulators (Flightmare, AirSim) | yes (Fig. 5) | yes, AirSim Blocks, SimpleFlight, no fine-tuning; reliable at 4 m/s, degrading at 7–10 m/s | **Partially reproduces.** It flies and avoids obstacles, but success at speed is below the paper's (n = 15 per policy). |
| Results insensitive to seed | n/a | two A seeds: −1.9111 vs −1.9105 final; 0.937 vs 0.932 held-out | n/a |

## 6. Caveats

- **One B seed, 20k iterations.** That's enough to show the gap, but not B's asymptote.
- **"Success" in training and in §3 is the code's collision-free criterion**, not goal reaching. Courses are sized so the goal is typically ~10–12 s away, so few 10 s rollouts reach it. That's why we report progress.
- **AirSim results are a small-sample, single-environment check:** 15 courses × 3 policies. They show transfer and the qualitative A/B difference, not a benchmark.
- **We did not reproduce:** the PPO baseline (not in the released code), the multi-agent results, or the authors' single-agent Flightmare validation (their release ships it as a ROS1/Flightmare workspace, `high_speed_flight_v1.tar.gz`, 1.9 GB).

## 7. Reproduce

```bash
# WSL, conda env diffphys, DiffPhysDrone at ~/ece780/DiffPhysDrone with third_party patches applied (git am)
bash scripts/overnight_queue.sh                       # A_seed0 -> B -> A_seed1 (~9 h on a 5070 Ti)
python scripts/plot_curves.py                         # figs/stage0_reward_curves.png
python scripts/eval_diffphys.py [--yaw_drift]          # §3 table + figs
```
```powershell
pwsh demo\run_demo.ps1                                 # AirSim GUI + interactive demo
demo\.venv\Scripts\python.exe demo\airsim_demo.py --save_frames --batch "speeds=4,7,10;seeds=1,2,3,4,5;policies=A0,A1,B"
demo\.venv\Scripts\python.exe demo\plot_runs.py demo\out\course_s1_v7_d1.json --out figs\airsim_topdown.png
```
