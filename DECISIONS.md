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
- Our own scripts and docs live in the Windows project folder (`C:\Users\tejas\dev\Waterloo\ECE780`, which is `/mnt/c/Users/tejas/dev/Waterloo/ECE780` from WSL). That keeps upstream diffs readable, per SPEC §9.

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
