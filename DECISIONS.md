# DECISIONS

One entry per non-obvious choice (date, decision, alternatives, why). Newest at the bottom.

---

### 2026-11-26: Build on `master` (original authors' code) plus a compatibility cherry-pick, not on `updated`
- **Decision:** I created branch `ece780-stage0` from `origin/master` (commit `2719361`, HenryHuYu's code). The only upstream change I took is the `AT_DISPATCH_FLOATING_TYPES(x.type()` → `x.scalar_type()` fix in `src/*.cu`, cherry-picked from `updated`. It's a pure API compatibility fix for PyTorch 2.8 and doesn't change any math.
- **Alternatives:** build on `updated` (az40's fork, verified on PyTorch 2.8 / RTX 5080).
- **Why:** `updated` is not "master + compat fixes". It contains research changes that would make Stage 0 a reproduction of something other than the paper:
  - `configs/single_agent.args` adds `--use_depth_ratio`, which changes the observation to log(depth_t/depth_{t-1}) with avg-pool instead of inverted max-pooled depth. It also adds `--grad_decay 0.92`, i.e. α = −ln 0.92 ≈ 0.083 s⁻¹, which is outside the paper's 0.25–4 range. Master uses the default 0.4 (α ≈ 0.92 s⁻¹).
  - `model.py` removes the `v_proj ×0.5` and `fc ×0.01` init scalings.
  - The optimizer changes to AdamW with explicit `weight_decay=0.01`. This one is actually the same as the PyTorch default, so it's a no-op.
  - The ground-affinity term changes from `coef + loss` to `coef * loss`. This is a real bug fix, but it changes the loss relative to the paper code (see the mismatch list in MORNING_REPORT).
  - `main_cuda.py` hard-imports `raft` from `/home/andrewzhang/RAFT/core/` plus `kornia`, so it would crash on import on our machine.
  - `env_cuda.py` only comments out the unused pure-PyTorch `_run`, so there's no functional change there.
- **Consequence:** our Run A is the authors' single-agent config as released. Nothing is "fixed toward the paper", and the known code/paper mismatches are left as-is and documented.

### 2026-11-26: Minimal bookkeeping patch to `main_cuda.py` (no change to the training math)
- **Added:** `--seed` (upstream had no seeding at all), `--run_dir` (TensorBoard + `metrics.csv` + checkpoints in one place), `--ckpt_every` full-state checkpoints (model + optimizer + scheduler + RNG, written atomically) with auto-resume, `--stop_iter` (stop early without changing the cosine LR schedule, which is tied to `--num_iters`), a NaN marker file, and `plt.close('all')` after the figure logging.
- **Why:** these are needed for unattended overnight runs that survive a crash, and for the seed/config logging that SPEC §9 asks for. Loss, model, env, and optimizer code are untouched; `git diff 2719361 -- main_cuda.py` shows exactly what changed.

### 2026-11-26: Code layout
- The upstream clone lives on the WSL ext4 filesystem (`~/ece780/DiffPhysDrone`, branch `ece780-stage0`) for build speed and to avoid 9P/drvfs quirks. Run outputs go to `~/ece780/runs/<run>`.
- Our own scripts and docs live in the project repository root. That keeps upstream diffs readable, per SPEC §9.

### 2026-11-26: Runs are queued sequentially, not concurrently, and B is shortened
- **Measured:** one process runs at 3.8 it/s. Two concurrent processes run at 2.15 it/s each (4.3 it/s combined), so a concurrent second seed would slow Run A by about 43%. The task said "only if it doesn't slow A much", so I chose the sequential queue A_seed0 → B → A_seed1. All three fit in one night (≈ 3.7 h + 1.5 h + 3.7 h).
- **B** keeps the identical cosine LR schedule (`num_iters 50000`) and stops at 20k iterations (`--stop_iter`, 1.9×10⁸ steps). Fig. 6c's BPTT curve is flat around −9 to −10 well before that, so it's enough to show the gap. Shortening via `--num_iters` would have changed the LR schedule as well.

### 2026-11-26: SPEC v2 adopted mid-session
- The user replaced SPEC.md with v2: the NTNU active-perception teacher, with DiffPhysDrone as student reference and stretch tool. `SPECv2.md` was copied over `SPEC.md`. As instructed, the DiffPhys Stage 0 runs continue unchanged. Mentions of "SPEC §5" above refer to v1, which is no longer in the repo; the v1 hyperparameter checklist is reproduced in MORNING_REPORT §2.

### 2026-11-26: Teacher reimplemented in plain PyTorch (`teacher/ntnu_teacher.py`)
- **Alternative:** use sample-factory's `create_actor_critic` + `Learner.load_checkpoint` (needs SF and the repo's encoder registration; ties our DAgger loop to SF internals).
- **Why:** a small, dependency-free module is easier to step in shadow mode, batch, and profile, and it runs on any box. It matches SF to about 4e-6 (see EXPERIMENTS `teacher-equiv`). It loads with `weights_only=True` after allowlisting the only non-tensor globals in the pickle (numpy scalar/dtype, `_codecs.encode`), which I checked with `pickletools` without unpickling.

### 2026-11-26: DAgger design defaults (sim-agnostic code in `distill/`)
- Labels = the teacher's Gaussian **mean** in raw policy space (pre-clamp), all 6 dims.
- The teacher is stepped every env step with its own GRU state (shadow mode). Its grid input is the env's grid, which reflects the executed trajectory and camera, so no separate mapper is needed. Its previous-action input is the **executed** action. (Alternative: the teacher's own last proposal. Rejected because it isn't the true state.)
- The driver is chosen per env-episode with probability β (iteration 0: β = 1, giving BC data; then β halves each iteration), so student hidden states are on-policy within an episode.
- Training uses windows of 32 steps with 8 burn-in steps and no loss on those. h is reset at the window start and at episode starts inside the window. Student input normalization is fit once on iteration-0 (teacher) data and then frozen.
- **Open (needs sim):** DCE latent sampled vs mean for labels and eval (AERIAL_GYM_PLAN §4.3), and deterministic vs stochastic teacher for the Table I reference.

### 2026-11-26: Students
- The "DiffPhys-sized" student is the DiffPhys stem on inverted depth, adaptive-max-pooled from 135×240 to **12×16**. The aspect ratio is distorted, but 9×16 doesn't survive the k2s2 → k3 → k3 stack, and 12×16 matches DiffPhys's pixel count and parameters (≈517 k).
- Known issue: at higher input resolutions the DiffPhys stem's flatten → Linear layer explodes (48×64 → 14 M params). For the resolution sweep, add strided or pooled stages before the linear layer instead of reading params at face value. TODO before Stage C.

### 2026-11-26: Overnight health monitoring
- `scripts/watchdog.sh` (tmux `watchdog`) runs in WSL every 5 min and costs no LLM tokens. It writes `runs/health.log` and alerts to `runs/ALERTS.log`. It kills a run whose metrics stall for 15 min, so the queue retry loop auto-resumes it, and relaunches the queue if its tmux session vanishes. The agent waits on `scripts/wait_alert.sh` and is only woken by an alert or by queue completion.

### 2026-11-27: AirSim demo of the Stage 0 policies (requested by Tejas)
- SPEC v2 lists AirSim as out of scope *for the project*. This is a demo and transfer check of the Stage 0 DiffPhysDrone policies only, requested explicitly. No project pipeline depends on it.
- **Used:** Microsoft AirSim v1.8.1 Windows `Blocks` (native GUI; the authors' release only ships Linux AirSim builds for the swarm task, and a ROS1/Flightmare workspace for single-agent).
- **Control conversion:** copied from the authors' `swarm/eval.py`, with the sign conventions verified empirically (`demo/probe_controls.py`).
- **Timing:** lock-stepped (`simPause` + `simContinueForTime`) so results don't depend on PC speed.
- **Courses:** generated in the style of the training worlds rather than using Blocks' own geometry (in-distribution obstacles, controlled density).
- AirSim renders debug lines into the depth camera, so markers are flushed before every flight.

### 2026-11-26: "α = 0" for Run B is `--grad_decay 1.0`
- The code multiplies ∂x_{t+1}/∂x_t (for p and v, in `run_backward_cuda_kernel`) by `grad_decay ** dt`. The paper's factor is e^{−αΔt}, so `grad_decay = e^{−α}`. Vanilla BPTT (α = 0) is therefore `grad_decay = 1.0`. This is the only change from Run A.

### 2026-11-28: Zero-shot transfer of Eduardo's distilled students & NTNU RL teacher into AirSim (no retraining)
- **Decision:** Evaluate both NTNU's pre-trained `Active+Grid+n_t` RL teacher (`best_000038464_19693568_reward_542.014.pth` + frozen `ICRA_vae.pth` + standalone CPU `OccupancyMapper`) and Eduardo's Aerial Gym-distilled students from `dudublad/ECE780T_Project` (`student_ceiling_dagger_r4.pt`, `student_ceiling_bc.pt`, unmodified) zero-shot in AirSim Blocks inside a paper-matched enclosed textured corridor (`airsim_ntnu/`).
- **Alternatives:** Retrain a teacher or student from scratch inside AirSim.
- **Why:** NTNU's teacher already transfers zero-shot from Aerial Gym to Gazebo and real hardware, and Eduardo's students use pure PyTorch (`StudentNet`, 515k params, 12×16 depth + 12-d FLU state + GRU192) trained in the enclosed ceiling environment. Empirically verified 100% teacher and 97.5% DAgger-r4 zero-shot success across 0/10/20/30 obstacles in AirSim.

### 2026-11-28: AirSim quadrotor scaling (`0.5×`), velocity PID (`Kp = 0.5`), and unobstructed camera mount (`0.60 m` local → `0.30 m` world)
- **Decision:** Scale AirSim's `drone` (`Quadrotor1`) by `0.5×` (`simSetObjectScale`), set SimpleFlight horizontal velocity `PIDGains(Kp=0.5)`, and mount `active_cam` at `(0.60, 0, 0)` actor-local FRD (`0.30 m` world forward at 0.5× scale), auto-measuring the exact world camera offset per episode for the teacher's `OccupancyMapper`.
- **Why (verified empirically via `probe_airsim.py`, `probe_scale_pid.py`, and paired 30-obstacle A/B test):**
  - Default `Quadrotor1` with prop guards is ~1.0 m wide (>2× NTNU's `d_coll = 0.4 m` quadrotor), causing self-occlusion of the 87° FOV depth camera unless pushed out to `X = 0.60 m` world. At `0.60 m` world offset, the no-grid student loses sight of obstacles 50 cm too early and dropped to 20% (1/5) at 30 obstacles, while the teacher's grid compensated (80%, 4/5).
  - Default SimpleFlight velocity `Kp = 0.2` has a sluggish `τ ≈ 0.9 s` (`vx(1 s) = 0.66 m/s`); `Kp = 0.5` gives `vx(1 s) = 1.01 m/s` (`τ ≈ 0.32 s`, zero overshoot), matching Aerial Gym's Lee velocity controller (`τ ≈ 0.3–0.4 s`).
  - Together, `scale = 0.5` + `Kp = 0.5` raised 30-obstacle success on identical seeds (`30100–30104`) from 80% → 100% (teacher) and 20% → 80% (DAgger-r4 and BC), with teacher exploration at 61.0% vs Paper Table I's 63.4%.

### 2026-11-28: Visually rich UE4 corridor in `Blocks.exe` with AR post-processed overlays
- **Decision:** Build the paper-matched enclosed corridor (`[10,12] × [5,8] × [4,6]` m, floor + 4 walls + ceiling, exact Aerial Gym URDF obstacle primitives) in `Blocks.exe` using procedural high-contrast architectural/hazard PNG textures via `simSetObjectMaterialFromTexture`, and project 3D goal rings, flight trajectory ribbons, and active camera FOV frustums in 2D post-processing onto the Unreal chase RGB feed (`airsim_ntnu/renderer.py`).
- **Why:** Avoids AirSim debug-line contamination of `DepthPlanar` (Gotcha G3), requires zero external multi-GB Unreal downloads, guarantees apples-to-apples geometry with arXiv 2602.01266v1, and produces full-bleed 1080p presentation clips.

### 2026-11-28: Differentiable Physics fine-tuning in a standalone PyTorch GPU surrogate (`diffphys_finetune/`) — zero AirSim training data
- **Decision:** Fine-tune Eduardo's `student_ceiling_dagger_r4.pt` using first-order analytical gradients through a vectorized PyTorch ray-OBB + quadrotor/camera-servo surrogate on RTX 5070 Ti (`0.4**dt` temporal gradient decay, smooth obstacle barrier `r_safe=0.44 m`, explicit smoothness loss, distance-gated anchor to frozen DAgger-r4, randomized speeds `1.0–2.0 m/s`, moving obstacles, open-sky/enclosed toggle, D455 noise), rather than fine-tuning in AirSim or installing Isaac Gym.
- **Why:** Preserves strict zero-shot evaluation in AirSim, respects the no-Isaac-Gym constraint on Blackwell RTX 5070 Ti, trains 350 iterations (`B=64, T=100`) in ~10.5 min on one GPU, and directly injects DiffPhysDrone-style smoothness and agility into the distilled weights.

### 2026-11-28: Zero-initialized FiLM camera-angle conditioning (`+576` params) & fair `3×3` median depth pre-filter control
- **Decision:** Implement Tejas's camera-angle FiLM gate `fused = img_feat * (1 + W @ [pitch, yaw] + b) + state_feat` (`cam_film = Linear(2, 192)` initialized to exact zeros) in `diffphys_finetune/film_student.py`, and evaluate a `0.06 ms` `3×3` median depth pre-filter (`cv2.medianBlur`) across ALL policies (`teacher_med`, `dagger_r4_med`, `student_dp_robust`, `student_film_dp_robust`) on D455 noise and clean corridors.
- **Why:** Zero-init guarantees step-0 identity with `student_ceiling_dagger_r4.pt` (+0.03 ms CPU latency), and applying the exact same `3×3` median pre-filter to Teacher and baseline DAgger-r4 cleanly separates pre-filter gains from DiffPhys/map-free gains.

### 2026-11-28: Diagnostic-driven v2 design (`student_v2_film1ch` vs `student_v2_film3ch`)
- **Decision:** After running 5 diagnostic AirSim blocks (`curiosity_diag/`: long20m, lturn90 passive-camera ablation, dense50/extreme85 adaptive braking, fast2x passive/median check), revised v2 to: (1) keep `w_anchor_cam = 0.20` gentle instead of forcing camera outputs back to `DAgger-r4` (diagnostics proved `student_film_dp` already uses 2.3× more active camera yaw and truly relies on it), (2) bake clearance-adaptive braking into the DiffPhys speed target (`clear_thresh = 1.35 m`) + expand obstacle curriculum to `M = 80` with 5 panels, (3) train with `--post_median_noise` + `5×` FiLM/stem LR, and (4) run a controlled 2-model ablation (`in_ch=1` vs resolution-invariant `in_ch=3` `[max_pool, avg_pool, ch0_t - ch0_{t-1}]`).
- **Why:** Isolates v2 training-recipe gains (learned clutter braking lifted `dense50` `66.7% → 83.3%` zero-shot!) from the 3-channel perception hypothesis (won `+7 pp` in-sim and `100%` on D455, but `1-ch` transferred better zero-shot to dense UE4 clutter).
