# MORNING REPORT: 2026-11-27 (Stage 0 night + SPEC v2 pivot prep)

> **TL;DR**
> - DiffPhysDrone builds and trains on the 5070 Ti in WSL2 (torch 2.8 / CUDA 12.8 / sm_120).
> - **All three overnight runs finished cleanly** (queue done 05:41; every run on attempt 1, no NaNs, no watchdog interventions).
> - **Stage 0 result (qualitative match):** decayed-gradient training (A, α ≈ 0.92) beats vanilla BPTT (B, α = 0) by ≈ 2.0 reward at equal sim steps (−2.35 vs −4.39 at 1.9×10⁸) and finishes at −1.91 at 4.8×10⁸. The two A seeds agree to within 0.001 at the end. B is stable (no blow-up) but learns a slower, more cautious policy. Plot: `figs/stage0_reward_curves.png`; details in "Final results" at the bottom.
> - For SPEC v2: the NTNU teacher has been dissected (AERIAL_GYM_PLAN.md). It is reimplemented in plain PyTorch and verified against sample-factory to ~4e-6.
> - A sim-agnostic student zoo, DAgger trainer, eval harness and mock env are written, with 11 tests passing. They can be dropped onto Eduardo's machine.
>
> *§1 below describes the overnight setup as launched; final numbers are in "Final results" at the bottom.*

---

## 1. What's running

| tmux session | what | log / outputs |
|---|---|---|
| `stage0` | `scripts/overnight_queue.sh`: **A_seed0 → B_bptt_seed0 → A_seed1**, sequential | `~/ece780/runs/<run>/{launch.log,train.log,metrics.csv,tb/,ckpt/}`, `~/ece780/runs/queue.log` |
| `watchdog` | `scripts/watchdog.sh`: health line every 5 min; kills stalled runs (>15 min without metrics) so they auto-resume; relaunches the queue if it disappears | `~/ece780/runs/health.log`, `~/ece780/runs/ALERTS.log` |
| (Windows) | hidden `wsl.exe … sleep 86400` keeps the WSL VM up. Windows sleep and hibernate are already "never". | |

| run | change | budget | finished (est. was) |
|---|---|---|---|
| `A_seed0` | reference Diff+GRU, master single-agent config, seed 0 | 50k it = 4.8×10⁸ sim steps | **00:33** (≈ 00:40), 3.66 h |
| `B_bptt_seed0` | same, `--grad_decay 1.0` (α = 0, vanilla BPTT) | 20k it = 1.9×10⁸ (same LR schedule) | **02:00** (≈ 02:10), 1.45 h |
| `A_seed1` | same as A, seed 1 | 50k it | **05:41** (≈ 05:50), 3.68 h |

The queue and watchdog tmux sessions have exited (queue done → watchdog wrote `QUEUE_DONE` and stopped), so `tmux ls` now reports no server. That is expected.

**Check status** (PowerShell):
```powershell
wsl -d Ubuntu-24.04 -- tail -5 /home/base/ece780/runs/health.log
```
```powershell
wsl -d Ubuntu-24.04 -- cat /home/base/ece780/runs/ALERTS.log
```
```powershell
wsl -d Ubuntu-24.04 -- tmux ls
```
**Plot A vs B** (with the paper's −5.15 / −5.92 lines). Output goes to `figs/stage0_reward_curves.png`:
```powershell
wsl -d Ubuntu-24.04 -- /home/base/miniconda3/envs/diffphys/bin/python /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/plot_curves.py
```
**TensorBoard:**
```powershell
wsl -d Ubuntu-24.04 -- /home/base/miniconda3/envs/diffphys/bin/tensorboard --logdir /home/base/ece780/runs --bind_all
```
**After a reboot:** re-run the queue. Finished runs are skipped and unfinished ones resume from `ckpt/last.pth` (≤ 1000 it lost). Then restart the watchdog.
```powershell
wsl -d Ubuntu-24.04 -- tmux new -d -s stage0 "bash /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/overnight_queue.sh 2>&1 | tee -a /home/base/ece780/runs/queue.log"
```
```powershell
wsl -d Ubuntu-24.04 -- tmux new -d -s watchdog "bash /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/watchdog.sh"
```

Health at 21:14: A_seed0 at iteration 4.3k, loss ≈ 3.0, train success ≈ 0.90, 3.6–3.8 it/s, GPU 45%, 5.7 GB used (≈ 4.9 GB of that is Windows/display). You closed processes around then, and the run was **not** affected: same PID, still on attempt 1, checkpoints current.

---

## 2. What was built, on which branch, and deviations

- **Repo:** `az40/DiffPhysDrone` cloned to `~/ece780/DiffPhysDrone` (WSL ext4). Work branch **`ece780-stage0` from `master`** (authors' code `2719361`), *not* `updated`. Why (details in DECISIONS.md): `updated` changes the research content. It switches the observation to log-depth-ratio, sets grad_decay 0.92 (α ≈ 0.08, outside the paper's 0.25–4), removes init scalings, fixes the ground-affinity bug, and hard-imports RAFT from someone's home dir, which would crash here. The only thing taken from it is the `x.type()` → `x.scalar_type()` compat fix in the CUDA files.
- **Our patch to `main_cuda.py`** is bookkeeping only: `--seed` (upstream had none), `--run_dir`, full-state checkpoints with auto-resume, `metrics.csv`, `--stop_iter`, a NaN marker, and closing matplotlib figures. The loss, model, env and optimizer are untouched. Auto-resume and determinism were both verified: seed 0 reproduces the loss bit-for-bit, and resume picks up at the right iteration.
- **Build:** conda env `diffphys` (Py 3.11, torch 2.8.0+cu128), extension built with `/usr/local/cuda-12.8`, `TORCH_CUDA_ARCH_LIST=12.0`.
- **Upstream `src/test.py` fails intermittently** on `v_next`. That isn't a bug: the kernel takes `ctl_dt` as a C `float`, so 1/15 is rounded (error ≈ 6e-7 on random inputs). With `ctl_dt` exactly representable in float32, forward and backward (including the gradient decay) match PyTorch to 1e-15.
- **PPO baseline:** not in either branch (no PPO/RL code at all). I didn't check the Zenodo archive (10.5281/zenodo.15250256). Under SPEC v2 the teacher is NTNU's, so this is moot.
- **Validation code** is a manual download: <https://drive.google.com/drive/folders/1uSgZQ3kp_EtijLHpmusu1n7NojZYbFMA>. Put it at `~/ece780/DiffPhysDrone/validation_code/` (single-agent: `validation_code/high_speed_flight/`). The multi-agent part needs an Unreal "Blocks" binary. **Not needed for SPEC v2** (DiffPhys is no longer evaluated head-to-head), so I didn't pursue it.

**Hyperparameters vs SPEC v1 §5** (code is ground truth; nothing was "fixed"):

| item | SPEC/paper | code (master single-agent config) | match? |
|---|---|---|---|
| envs / steps / dt | 64 / 150 / 1/15 s | 64 / 150 / dt ~ N(1/15, (0.1/15)²) **re-sampled every step** | ✓ (dt jittered) |
| λv, λa, λj | 1, 0.01, 0.001 | 1, 0.01, 0.001 | ✓ |
| λc (obstacle) | 2 | **3.0** (`--coef_obj_avoidance 3.0`; master's default is 1.5) | ✗ |
| β1, β2 | 2.5, 32 | softplus(−32·d) ✓; β1 = 7.5/3.0 = 2.5 ✓, but the softplus term is **also multiplied by approach speed v_c**, and v_c is clamped to ≥ 1 (paper: v_c nullifies when moving away) | ~ |
| extra loss terms | none | velocity-estimate MSE (λ = 2), plus **ground-affinity `relu(z)²` always added with weight 1** because of the `coef + loss` bug (`coef_ground_affinity` is 0) | ✗ |
| gradient decay | e^{−αΔt}, α ∈ [0.25, 4] | `grad_decay ** dt` on ∂p, ∂v in the CUDA backward; 0.4 → **α = 0.92 s⁻¹** | ✓ |
| drag | quadratic | quadratic coefficient **zeroed** in `Env.reset` (`drag_2[:,0] = 0`); only linear drag 0.3–0.45 | ✗ |
| network | conv 32(k2)/64(k3)/128(k3), **stride 1**, LeakyReLU → 192, add-fusion, GRU, FC | same, but the first conv is **k2 stride 2**; GRU(192); FC → 6 (accel + velocity estimate); state = [v (odom), target v, up-vector, margin] | ~ |
| input | inverted, max-pooled 16×12 depth | `3/clamp(d,0.3,24) − 0.6 + N(0,0.02)`, max-pool 4 from 64×48 | ✓ |
| speeds | — | max speed (0.75 + 2.5u)·4 → **3–13 m/s** per batch | — |

**Throughput:** ≈ 3.8 it/s, so 50k it ≈ 3.7 h. The paper reports 0.8 h on an RTX 4090. GPU utilization is only ≈ 45%: it's kernel-launch/CPU-bound (batch 64, many tiny kernels, WSL). Running two processes concurrently adds only 13% total throughput. CUDA graphs or a larger batch would be the speed levers if we ever need more DiffPhys runs.

**"Reward" scale caveat:** the logged −loss passed −5.15 within about 5×10⁶ steps and was ≈ −3.0 at 4×10⁷. Our curve can't be compared to Fig. 6b on absolute value. The code's total loss contains extra terms (above), and the paper doesn't say exactly which quantity it plots. **The bar is qualitative:** a fast rise and plateau for A, and a large persistent gap for B (BPTT). That gap was already obvious at 300 iterations: loss 11.2 vs 5.9, speed stuck at 1.2 m/s.

---

## 3. SPEC v2: what I found and built tonight

**Read AERIAL_GYM_PLAN.md** (the full write-up). Highlights:
- **One policy ships:** `examples/pre-trained_network/default_network` (APPO, 19.7M env steps "best" + two "latest"), plus the frozen DCE (`ICRA_vae.pth`, identical to Aerial Gym's copy). There are no other variants. It's almost certainly **Active+Grid+n_t**: the released reward includes the n_t exploration term, and it's the hardware policy. But the checkpoint's training commit isn't public. **Verify via exploration % at 30 obstacles (≈ 63% vs ≈ 43%).**
- **Shadow mode is clean here:** the occupancy grid is an *env* property, built from the executed camera rays. The teacher's grid in shadow mode is just `obs["observations_map"]`. Its private state is only its GRU(64) plus the choice of previous action (use the executed one).
- **Code ≠ paper in several places** (we match the code): episodes are 15.1 s (not 10 s); free-space ray-casting goes to 5 m (not 3); camera limits are ±60°/±45° (not ±90°); **depth noise is off** in the shipped config; the local grid is rotated by full attitude; **success is evaluated only at the time-out step** (within 1 m); the eval envs have no panels or top wall; and **there's no 0-obstacle env config**, so we have to create one.
- **Install gotchas** for the Pascal box: Python 3.8, the `gymutil.py` `parse_known_args` patch, `LD_LIBRARY_PATH`/`VK_ICD_FILENAMES`, urdfpy from source, the legacy `gym` package also needed, run from the repo root, and set `headless=True` for the enjoy scripts. Full list in PLAN §6.

**Code delivered** (project folder; Py 3.8/torch 1.13-compatible; tests run here on CPU):

| path | what | status |
|---|---|---|
| `teacher/ntnu_teacher.py` | plain-PyTorch teacher; loads the SF checkpoint with `weights_only=True` | verified vs SF: max diff 3.8e-6 |
| `teacher/check_against_sf.py` | re-run this on the sim box (uses the repo's real `CustomEncoder` there) | PASS here |
| `students/models.py` | `teacher_arch`, `grid_mlp` (width-scaled 3D ResNet), `nogrid_dce` (GRU size sweep), `nogrid_cnn` (DiffPhys stem, res/width sweep); params/MACs/CPU-latency helpers | tested |
| `distill/interface.py`, `distill/dagger.py` | sim-agnostic env contract; sequence buffer; shadow-teacher collector with per-episode β mixing; windowed recurrent trainer; DAgger loop | tested |
| `distill/mock_env.py` | batched mock with the same obs/semantics: grid accumulated from executed camera rays, servo camera, auto-reset, success-at-timeout, in-place obs overwrite | tested |
| `eval/harness.py` | exactly-N-episodes eval with Wilson CIs, teacher or student | tested on mock |
| `distill/aerialgym_adapter.py` | wraps `NavigationActiveCameraTask` into the contract; captures exploration % before the reset zeroes the map (both definitions) | **UNTESTED draft**, needs the sim |
| `tests/` | 11 tests (`python -m pytest -q tests`) | 11/11 pass |
| `scripts/student_costs.py` | cost table → `figs/student_costs.json` | run |

---

## 4. Cost picture (1 CPU thread, batch 1, this machine)

| model | params | MMAC | CPU ms |
|---|---:|---:|---:|
| TEACHER DCE encoder (270×480, frozen) | 2.12 M | 358.0 | 7.17 |
| TEACHER grid encoder (3D ResNet) | 73 k | 24.0 | 2.45 |
| TEACHER MLP + GRU + head | 200 k | 0.2 | 0.05 |
| TEACHER mapping (ray-march 32k rays × 101 samples + crop) | — | ? | **TODO** |
| student teacher_arch (from scratch) | 272 k | 24.2 | 2.58 |
| student nogrid_dce GRU64 / GRU256 (*plus* the DCE's 358 MMAC) | 89 k / 312 k | 0.09 / 0.31 | 0.05 |
| student nogrid_cnn 12×16 w = 1 (**DiffPhys-sized**) | 517 k | 1.46 | 0.20 |
| student nogrid_cnn 12×16 w = 0.5 / 0.25 | 131 k / 34 k | 0.37 / 0.09 | 0.15 / 0.14 |

Framing implication: the teacher's *trainable* head (273 k params) is smaller in params than the DiffPhys student (517 k). The teacher's cost is the DCE plus the 3D convs plus mapping: about 380 MMAC before mapping, versus 1.5 MMAC for the DiffPhys-sized student. **Use MACs and latency (including mapping) as the headline cost axes, not params.** Also, the DiffPhys stem doesn't scale to high resolution as written (48×64 gives 14 M params from the flatten → linear layer). Fix that before the resolution sweep (DECISIONS).

---

## 5. Issues and open questions

1. **Deadline:** SPEC v2 has `____`; v1 said Dec 4 (8 days). Please fill it in. The day-one plan below assumes that date.
2. **Teacher label determinism:** use the sampled DCE latent (as in training) or μ? And is Table I deterministic or stochastic? Decide from a quick 30-obstacle eval of both (PLAN §3.1, §4.3).
3. **Mapping cost** for the report needs our own standalone grid builder. The hardware mapper isn't released.
4. **0-obstacle eval** needs a new env config (5 lines).
5. DiffPhys reproduction: absolute reward isn't comparable (§2). Judge by the curve shape and the A vs B gap. Run A shows occasional transient loss spikes (e.g. near 1.3×10⁷ and 4.5×10⁷ steps: loss up to about 12, train success dipping about 5 pp) that recover within a few hundred iterations. They're plausibly single hard batches through the long BPTT horizon. Worth a glance on the final curve, not a blocker.
6. Git: the DiffPhys branch commits use a placeholder identity (`ECE780 <noreply@anthropic.com>`), since WSL git has no `user.name`. The project folder itself isn't a git repo yet. Do you want one (and a shared remote for Eduardo and Andy)?

## 6. Recommended next steps (tomorrow)

**Tejas (this box):**
1. Look at `figs/stage0_reward_curves.png`. Sign off on the Stage 0 exit check (A rises and plateaus; B is far below or NaNs). Save `A_seed0/ckpt/checkpoint0004.pth` as reference policy R for the stretch goal.
2. Make the project a git repo and share `teacher/ students/ distill/ eval/ tests/ scripts/` with the team.
3. Write the standalone grid builder (same ray-march rule) and time it, which finishes the teacher cost breakdown.
4. Fix the DiffPhys stem for higher resolutions (strided or pooled stages) and set the student sweep configs.

**Eduardo's machine (day-one plan, detail in AERIAL_GYM_PLAN §8):**
1. Run `example_30obstacles.sh` headless. Measure VRAM and steps/s at num_envs 16/64/128/256.
2. Run `python -m teacher.check_against_sf --ap_repo <clone>`. It must PASS with the repo's real encoder.
3. Validate `distill/aerialgym_adapter.py` (3 checks in its header). Add the 0-obstacle config.
4. Teacher eval: 30 obstacles, 256 episodes, deterministic vs stochastic and sampled vs mean latent. Then the full 0/10/20/30 × 1024 episodes. Compare to Table I (94.3/2.8/2.9, exploration 63.4%).
5. DAgger smoke test: 10k teacher-driven samples → train the DiffPhys-sized student → 64-episode eval. Then the Stage B exit check with the `teacher_arch` student.

**Andy:** start from `distill/dagger.py` + tests on any machine. Next pieces: disk-backed buffer (memmap chunks; 1M samples ≈ 15 GB), a student sweep config file, and BC-vs-DAgger at one size.

---

## Final results (queue finished 2026-11-27 05:41)

All three runs exited 0 on their first attempt. No NaN markers, no alerts besides `QUEUE_DONE`, no watchdog kills or restarts. Throughput held at 3.75–3.83 it/s all night.

![reward curves](figs/stage0_reward_curves.png)

"Reward" = −(training loss), mean over the last 1,000 iterations unless stated otherwise. "Success" = fraction of the training batch with no collision over the 150-step rollout (training-batch metric, not a held-out eval).

| run | sim steps | wall | reward @ 1.9×10⁸ (it 19–20k) | final reward | final train success | final avg / max speed (m/s) |
|---|---|---|---|---|---|---|
| `A_seed0` (α ≈ 0.92) | 4.8×10⁸ | 3.66 h | −2.35 | **−1.911** | 0.937 | 6.27 / 8.75 |
| `A_seed1` (α ≈ 0.92) | 4.8×10⁸ | 3.68 h | −2.38 | **−1.911** | 0.937 | 6.29 / 8.68 |
| `B_bptt_seed0` (α = 0) | 1.9×10⁸ | 1.45 h | **−4.39** | (= left; stopped at 20k) | 0.967 | 4.78 / 7.86 |

Reading:
- **A vs B (the Stage 0 question): qualitatively matches the paper.** At equal sim steps, decayed gradients reach ≈ 2.0 higher reward than vanilla BPTT, and A keeps improving through 4.8×10⁸ while B is creeping up slowly (−4.95 at 5k → −4.68 at 10k → −4.39 at 20k). Paper Fig. 6c shows the same ordering.
- **Where B loses:** almost all of the gap is the speed-tracking terms (`loss_v` 3.76 vs 1.54 and `loss_speed` 4.27 vs 1.92 at 20k). B flies about 20% slower and is more jerky (`loss_d_jerk` 131 vs 114). It pays for that with *fewer* collisions (success 0.967 vs 0.919; `loss_obj_avoidance` 0.050 vs 0.094). So B converged to a conservative, slow policy rather than failing outright.
- **Differences from the paper, as expected:** (i) absolute values aren't comparable (our A passed the paper's −5.15 line at ≈ 2×10⁷ steps and B ends above it too, because the logged loss isn't the quantity in Fig. 6b; see §2). (ii) The paper's BPTT curve is noisier and lower. Ours didn't diverge or NaN, even though `main_cuda.py` has no gradient clipping. The likely reason is that the 150-step horizon at this dt is short enough for undecayed gradients to stay finite, but I haven't checked gradient norms. Either way it doesn't change the conclusion.
- **Seed variance:** small. The A seeds differ by up to ≈ 0.35 reward early (it 5k: −3.24 vs −2.89) but converge to −1.9111 vs −1.9105 at the end, and success is 0.9375 vs 0.9374. (Identical to 3 decimals is a coincidence. The underlying numbers and the curves differ; check `metrics.csv`.)
- **Transient spikes** in A (visible as short dips, e.g. around 1.5×10⁸) recover within a few hundred iterations. They aren't NaNs.

Artifacts:
- **Reference policy R** for the stretch goal is `~/ece780/runs/A_seed0/ckpt/checkpoint0004.pth` (model-only, iteration 49,999 → 50k). `A_seed1/ckpt/checkpoint0004.pth` is an equally good second copy.
- Full state for resuming or fine-tuning is `ckpt/last.pth` in each run.
- TensorBoard logs are in `runs/*/tb`.

**Stage 0 exit check:** A rises and plateaus, B stays well below it, and two seeds agree. I'd call it passed. It's your sign-off.
