# SPEC (v2): Distilling a Heavy RL Navigation Policy into a Tiny Recurrent Student (ECE 780 Final Project)

> **How to read this spec.** This gives you context, goals, and a starting plan. The plan is a set of *informed
> defaults*, not mandates. It was written before anyone ran the code, so parts will be wrong. Pursue the
> **research goal**, not the letter of this document. Verify claims against the actual code and papers, choose the
> most logical path you can justify, and log deviations in `DECISIONS.md`.
>
> **v2 change log:** The RL paper is now **Malczyk, Kulkarni & Alexis, "Reinforcement Learning for Active
> Perception in Autonomous Navigation" (arXiv 2602.01266, ICRA 2026)**, replacing Xing et al. (whose code is
> not public). Code **and a pre-trained policy** are released, so we no longer train an RL teacher from scratch.
> DiffPhysDrone moves from "head-to-head baseline" to "architecture reference + stretch fine-tuning tool".

---

## 0. TL;DR

- **Teacher:** NTNU's released RL policy (APPO, Aerial Gym). It is genuinely heavy: a frozen depth encoder (DCE),
  a 3D ResNet over a 21³ ego-centric occupancy grid that must be **built online from a depth history**, an MLP,
  and a GRU. It flies with an actuated (pan-tilt) camera.
- **Question:** How small can a DAgger-distilled student be while retaining teacher performance? In particular,
  **can a small recurrent depth-only student internalize the occupancy grid's benefit through memory**, removing
  the mapping module entirely at deployment?
- **Built-in baseline:** the paper's own ablation. RL trained *without* the grid ("Active") gets 83.2% success and
  16.3% crashes at 30 obstacles, vs. 95.4% success and 2.6% crashes *with* it ("Active+Grid"). A distilled
  no-grid student landing meaningfully above the no-grid RL policy is a clean, publishable-shaped positive result.
- **Student design reference:** DiffPhysDrone (Nature MI 2025), a tiny CNN+GRU on low-res depth that runs on a
  US$21 ARM board.

## 1. Project context

- **Course:** ECE 780 Robot Learning (UWaterloo, Prof. Roya Firoozi). Final project, 3-person team.
- **Team:** Tejas, Eduardo, Andy. Suggested split: Eduardo = Aerial Gym / teacher rollouts / eval harness;
  Andy = DAgger + student sweep; Tejas = student architecture, DiffPhys work, compute/infra, stretch extension.
- **Deadline:** `____` (fill in). Scope everything against it. The floor deliverable wins over everything else.
- Positive or negative results are both scientifically fine. The team would prefer a positive headline; the
  design below includes at least one axis where a positive result is very likely (Section 2).

## 2. Research framing

### Hypotheses
- **H1 (near-certain):** shrinking the grid and depth encoders while *keeping* the grid retains most teacher
  performance down to small sizes.
- **H2 (the interesting one):** a recurrent student *without* the grid, distilled from the grid-equipped teacher,
  significantly beats the paper's no-grid RL policy ("Active": 83.2% success / 16.3% crash at 30 obstacles),
  approaching the teacher. Rationale: the teacher's actions encode grid-derived knowledge, and DAgger supervises the
  student's memory directly, whereas RL-from-scratch apparently failed to learn to use its GRU for this.
- **H3:** there's a capacity/resolution knee below which no-grid students collapse. Locate it.

### Why this is a good compression story
Deployment cost isn't just network FLOPs. The teacher also needs an online local mapping pipeline (ray-casting
depth into a voxel grid every step) plus a 3D conv encoder. Removing the grid removes a whole module.
**Measure the grid-construction cost too**, not just inference.

### Compression axes (let the evidence decide which matter)
- Grid kept vs. removed (headline axis).
- Depth encoder: frozen DCE vs. small trainable CNN (DiffPhys-style) at various resolutions.
- Grid encoder width/depth (if grid kept).
- GRU hidden size; temporal context length.
- Optional: int8 quantization.

## 3. Goals (tiered)

| Tier | Deliverable |
|---|---|
| **Floor** | Teacher reproduced: released policy evaluated with the paper's protocol, numbers roughly matching Table I. DAgger pipeline working. ≥3 students including at least one no-grid student. Retention vs. params / FLOPs / CPU latency (including grid-construction cost for grid students). Comparison against the paper's Table I baselines. |
| **Target** | Fuller sweep along the axes above; robustness across obstacle densities 0/10/20/30; exploration % (paper's metric); short failure-mode analysis (where no-grid students crash: obstacles that left the FOV?). |
| **Stretch** | Fine-tune the best no-grid student: (a) RL fine-tuning in Aerial Gym, Xing-style performance-adaptive PPO/APPO with an asymmetric critic that sees privileged info (grid/global map); and/or (b) differentiable-physics fine-tuning via a surrogate of the task built in the DiffPhysDrone simulator, evaluated back in Aerial Gym (high risk, see Section 6). |
| **Shoot for the stars** | A no-grid student that matches the teacher's success/crash rates at a small fraction of the deployment cost. |

**Out of scope:** real hardware, other simulators (AirSim, Isaac Lab ports), training a new RL teacher from scratch
(unless the released checkpoint turns out unusable; ask first).

## 4. Compute & environment facts (verified late Nov 2026; re-check if anything fails)

- **Aerial Gym runs on NVIDIA Isaac Gym Preview 4**: legacy, closed binaries, PhysX GPU kernels only up to
  SM_80, Python ≤ 3.8. **It cannot run on Tejas's RTX 5070 Ti (Blackwell, sm_120). Don't try to make it.**
- Aerial Gym work runs on **Eduardo's Pascal-era machine** (he already has the sim running) or on a pre-Blackwell
  cloud/lab GPU (Ampere/Ada) if the 8 GB card is too slow. Reduce `num_envs` as needed.
- **The 5070 Ti** runs DiffPhysDrone (CUDA ≥ 12.8, PyTorch ≥ 2.7, in WSL2/Ubuntu), student architecture
  prototyping, and anything sim-agnostic.
- Students are small; supervised DAgger training can live on the same box as the sim. Avoid a ping-pong data
  pipeline between machines unless it clearly pays off.

## 5. Source material

### Teacher paper: Malczyk, Kulkarni, Alexis (arXiv 2602.01266, ICRA 2026)
Code: `https://github.com/ntnu-arl/active-perception-RL-navigation`. Pre-trained policy reported under
`examples/pre-trained_network`. **Verify which variant it is** (likely Active+Grid+n_t, the one deployed on
hardware) and whether other variants or DCE weights ship too. Requires Isaac Gym + Aerial Gym; the README notes a
required patch to Isaac Gym's `gymutil.py` argument parser.

Key facts (verify against code):
- **Observation:** unit goal direction + distance (vehicle frame), roll and pitch, linear and angular velocity,
  camera pitch/yaw, previous action (6-D), DCE latent of the current depth image, and a 21×21×21 ego-centric
  occupancy grid at 0.1 m resolution (free/occupied/unknown), built by ray-casting depth up to 3 m and accumulating
  over time.
- **Action (6-D):** body velocity command (±1 m/s per axis), yaw rate (±1 rad/s), camera pitch and yaw setpoints
  (±π/2 in sim). The camera is modelled with first-order servo dynamics.
- **Network:** grid → 3D ResNet encoder (IMPALA-style); depth → frozen pre-trained DCE; concatenated with state →
  MLP 256-128-64 (ELU) → GRU(64) → actions.
- **Training:** APPO (Sample Factory), ~2 h on an RTX A6000. Global occupancy map used only for rewards (privileged).
- **Env:** corridor scenes, roughly 10–12 × 5–8 × 4–6 m, random primitive obstacles; start/goal at opposite ends;
  10 s episodes; 10 Hz control, 100 Hz physics; depth FOV 86°×57°, range 0.2–10 m; heavy domain randomization
  (disturbance wrenches, observation noise, camera pose noise, controller time-constant ±12%, depth noise + dropout).
- **Eval protocol:** success = within 1 m of goal; crash = collision; timeout at 10 s. Obstacle counts 0/10/20/30.
  Exploration % = fraction of environment voxels observed, measured at 30 obstacles.
- **Table I reference (30 obstacles, success / timeout / crash):** Static 65.3/2.3/32.4 · Static+Grid 85.5/9.7/4.8 ·
  Active 83.2/0.5/16.3 · Active+Grid 95.4/2.0/2.6 · Active+Grid+n_t 94.3/2.8/2.9 (exploration 63.4%).

### Architecture reference: DiffPhysDrone (Zhang et al., Nature MI 2025)
Repo (Blackwell-working fork): `https://github.com/az40/DiffPhysDrone`. Policy: inverted max-pooled 16×12 depth →
3 conv layers (32/64/128 channels) → 192-d, fused with state by addition → GRU → action. Differentiable point-mass
sim with temporal gradient decay. A Stage 0 reproduction may already be running on the 5070 Ti. Keep it, since it
feeds the stretch goal and the student design.

### Method reference: Xing et al., "Bootstrapping RL with Imitation for Vision-Based Agile Flight" (CoRL 2024)
Lessons to reuse: plain BC failed, DAgger worked; longer observation history helped students a lot;
performance-adaptive fine-tuning (critic warm-up with actor frozen, LR and clip range scaled by reward ratio) and an
asymmetric privileged critic prevented catastrophic forgetting.

## 6. Default plan (with exit checks)

### Stage A: Teacher bring-up and reproduction (Aerial Gym box)
- Install per repo README; load the released policy; run the paper's eval protocol.
- **Exit check:** success/crash rates roughly match the corresponding Table I row at 0/10/20/30 obstacles.
  "Roughly" is the bar; don't chase decimals.
- Build the **eval harness** once (fixed held-out seeds, densities, metrics incl. exploration %, Wilson CIs).
  Every policy goes through it.
- Profile the teacher's deployment cost: grid construction per step, DCE, grid encoder, MLP+GRU, all separately.

### Stage B: DAgger pipeline
- **Shadow-mode teacher:** the teacher must be stepped along the *student's* trajectory with its own consistent
  GRU hidden state and its own online grid, so its labels are what it would actually output in that state.
  Getting this wrong silently corrupts every label. Check it carefully.
- Use the teacher's deterministic action (distribution mean) as the label, all 6 dims including camera commands.
- Students see only what they're allowed to: no-grid students get depth (+ camera angles, state, goal, previous
  action); grid students also get the grid.
- Recurrent training on sequences, with correct hidden-state resets and truncated-BPTT windows.
- Plain BC as a baseline at one size (expect it to underperform).
- **Exit check:** a student matching the teacher's architecture approximately recovers teacher performance. This
  validates the pipeline before shrinking anything.

### Stage C: Compression sweep
- Grid-kept students at decreasing encoder sizes; no-grid students from "DCE + bigger GRU" down to
  "DiffPhys-sized CNN on low-res depth".
- Per student: params, FLOPs/MACs, single-thread CPU latency (batch 1, warm-up excluded), **plus grid-construction
  cost if applicable**; success/crash/timeout across densities; exploration %.
- **Exit check:** retention plots with the paper's Static / Active / Active+Grid rows overlaid as reference lines.

### Stage D (stretch): Fine-tuning
- **(a) Most practical:** RL fine-tuning of the best no-grid student in Aerial Gym, using the paper's reward, with
  a critic that gets privileged info (grid or global map) and Xing-style adaptive update scaling.
- **(b) Ambitious:** a differentiable surrogate in the DiffPhysDrone sim: point mass + first-order velocity tracking
  + first-order camera servo (all trivially differentiable), depth rendered at the camera pose, loss = progress +
  collision barrier + smoothness. Fine-tune there, evaluate in Aerial Gym. The sim-to-sim gap is itself a finding.
  **Propose a concrete design and get a thumbs-up before building this.**

## 7. Fairness rules

- One eval harness, same held-out seeds, same success definition, for every policy (teacher included).
- Report data budgets (DAgger samples, fine-tuning samples) and wall-clock per method.
- ≥3 seeds for anything headline; report spread.
- Compare against the paper's Table I numbers only as reference; our own re-evaluation of the teacher is the real
  baseline.

## 8. Research autonomy & guardrails

**Do, at every stage:** read the actual code path before trusting it; run tiny versions first; compare against a
known number; re-read Section 0 at the start of each stage and ask whether the current task serves it; if a
default here looks wrong, check the paper and code, decide, and log why.

**Timebox:** environment/build issues ~2 h, then write up and ask. Don't chase exact paper numbers. Anything
needing a new simulator, task, or action space: propose first.

**Ask the humans before:** changing the research question, dropping a floor item, retraining the teacher,
committing >1 day of compute to one run, or spending money on cloud GPUs.

## 9. Working agreements

- `DECISIONS.md` (choices + reasons, especially deviations), `EXPERIMENTS.md` or W&B (run ID, config, seed,
  commit, metrics, one-line takeaway).
- Config-driven runs, fixed and logged seeds, regular checkpoints.
- Keep upstream repos mostly untouched; put our code alongside (`distill/`, `students/`, `eval/`, `finetune/`,
  `configs/`, `scripts/`). Write student models and the DAgger trainer against a **sim-agnostic interface** so they
  can be unit-tested with a mock env on any machine.

## 10. Expected report outputs

1. Teacher reproduction vs. Table I.
2. Teacher deployment-cost breakdown (mapping vs. encoders vs. head).
3. **Headline:** retention vs. cost, grid vs. no-grid students, with the paper's ablation rows as reference lines.
4. BC vs. DAgger at one size.
5. Failure-mode analysis for no-grid students.
6. (Stretch) fine-tuning results.

## 11. Open questions (investigate, don't pre-decide)

- Which variant is the released checkpoint, and does it include n_t behaviour (camera exploration)? Does the
  student inherit the camera behaviour, and does exploration % drop when the grid is removed?
- Does the no-grid student need a longer temporal context than GRU(64) to replace the grid?
- Is the frozen DCE worth keeping, or does a small trainable CNN do as well under distillation?
- Where do no-grid students fail: obstacles that left the FOV, narrow gaps, or high density generally?
