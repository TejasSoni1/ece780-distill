# EXPERIMENTS

Common to all Stage 0 runs unless noted:
- **Code:** `~/ece780/DiffPhysDrone` (WSL), branch `ece780-stage0`, commit `973c408` = upstream `master@2719361` + the PyTorch 2.8 `scalar_type()` compat fix + bookkeeping-only patches. Run `git diff 2719361` there to see them.
- **Env:** conda `diffphys` (Python 3.11, torch 2.8.0+cu128, CUDA toolkit 12.8 for the extension build, `TORCH_CUDA_ARCH_LIST=12.0`). GPU is an RTX 5070 Ti under WSL2 Ubuntu 24.04.
- **Base config:** `configs/single_agent.args` from master, unmodified: `--single --speed_mtp 4 --coef_d_acc 0.01 --coef_d_jerk 0.001 --ground_voxels --random_rotation --yaw_drift --coef_collide 7.5 --coef_obj_avoidance 3.0 --cam_angle 20 --fov_x_half_tan 0.82`. Everything else is the argparse default: batch 64, timesteps 150, num_iters 50000, lr 1e-3 cosine to 1e-5, grad_decay 0.4.
- **Launcher:** `scripts/launch_run.sh <run> configs/single_agent.args [extra]`, called from `scripts/overnight_queue.sh` (tmux session `stage0`). Outputs go to `~/ece780/runs/<run>/`: `launch.log` (exact cmd + commit), `train.log`, `metrics.csv` (every 25 it), `tb/`, `ckpt/last.pth` (full state every 1000 it, auto-resume), `ckpt/checkpoint000k.pth` (model only, every 10k it), `args.json`.
- **Sim steps** = iter × 64 × 150 = iter × 9,600. 50k it = 4.8×10⁸ (Fig. 6b x-range).
- **"Reward"** = −(logged total training loss). See MORNING_REPORT for why its absolute value isn't comparable to the paper's −5.15.

| run id | change vs base | seed | budget | status (final, 2026-11-27 05:41) | headline | takeaway |
|---|---|---|---|---|---|---|
| `smoke_A` | `--stop_iter 600 --ckpt_every 200` | 0 | 600 it (5.8e6 steps) | done | loss 21.8 → 5.5, train success 0.50 → 0.84, speed 1.2 → 3.6 m/s, 3.8 it/s, 564 MiB peak | training works on sm_120; learns fast |
| `smoke_B` | `--grad_decay 1.0 --stop_iter 300/400` (+ resume test) | 0 | 400 it | done | loss 22.4 → 11.2 at it 275 (A: 5.9); speed stuck ~1.2 m/s | BPTT failure visible immediately; auto-resume verified |
| `A_seed0` | none (reference Diff+GRU) | 0 | 50,000 it = 4.8e8 steps | done 00:33, 3.66 h, attempt 1 | final reward −1.911 (−2.35 @ 1.9e8), success 0.937, avg speed 6.27 m/s | rises fast then keeps improving slowly; reference policy R = `ckpt/checkpoint0004.pth` |
| `B_bptt_seed0` | `--grad_decay 1.0` (α = 0, vanilla BPTT), `--stop_iter 20000` (same 50k cosine schedule) | 0 | 20,000 it = 1.9e8 steps | done 02:00, 1.45 h, attempt 1, no NaN | final reward −4.39, success 0.967, avg speed 4.78 m/s | ≈ 2.0 below A at equal steps, all of it in speed tracking; slow, cautious policy, not divergence |
| `A_seed1` | none | 1 | 50,000 it | done 05:41, 3.68 h, attempt 1 | final reward −1.911, success 0.937, avg speed 6.29 m/s | matches seed 0; seed spread is small after ~1e8 steps |

Throughput measurements (Run A config): 1 process 3.8 it/s (GPU util about 45%, launch-bound). 2 concurrent processes 2.15 it/s each (4.3 total). So runs are queued sequentially, not concurrently.

Plot: `python /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/plot_curves.py` (in WSL, env `diffphys`) writes `figs/stage0_reward_curves.png`.

### Post-training evaluations (2026-11-27)

| id | what | result |
|---|---|---|
| `dp-eval` | `scripts/eval_diffphys.py`: 2,048 held-out worlds per policy (seeds 10000–10007 × 256) in the DiffPhysDrone sim, identical worlds and noise across policies, target recomputed toward the goal every step | A0 0.937 collision-free at 5.97 m/s avg, progress 0.86; A1 0.932 / 5.98 / 0.86; B 0.973 / 4.45 / 0.51. Results in `results/diffphys_eval/` |
| `dp-eval-drift` | same with the training-time yaw-drift perturbation (`--yaw_drift`) | A0 0.941 / 6.41; A1 0.940 / 6.38; B 0.979 / 4.83. Results in `results/diffphys_eval_yawdrift/` |
| `airsim-batch` | `demo/airsim_demo.py --batch`: AirSim 1.8.1 Blocks, 15 random forests (target 4/7/10 m/s × 5 seeds) × {A0, A1, B}, lock-stepped at 15 Hz sim time | see RESULTS.md §4. Results in `results/airsim/` |
| (discarded) | first AirSim batch, stopped after 2 runs: debug trajectory lines were being rendered into the depth camera, so later policies saw earlier trails | fixed (markers flushed before each flight); data not used |

---

## Teacher / distillation infrastructure (no training yet)

| id | what | result |
|---|---|---|
| `teacher-equiv` | `python -m teacher.check_against_sf` on CPU (sample-factory 2.1.1, verbatim `CustomEncoder`) vs our plain-PyTorch `NTNUTeacher` on `best_000038464_19693568_reward_542.014.pth`, 256 envs × 50 recurrent steps with random resets | **PASS**: max\|Δmean\| 2.1e-6, max\|Δlog_std\| 1.2e-6, max\|Δh\| 3.8e-6 |
| `unit-tests` | `python -m pytest -q tests` (mock env; CPU) | **11 passed**: clone-safety, exact shadow-teacher label replay, per-episode β mixing, window contiguity, DAgger error reduction for teacher_arch / nogrid_dce / nogrid_cnn, real teacher steps in mock env, eval harness exact-N + Wilson |
| `costs` | `python scripts/student_costs.py` → `figs/student_costs.json` (1 CPU thread, batch 1) | see MORNING_REPORT §4 |
