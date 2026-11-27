# AERIAL_GYM_PLAN: Teacher bring-up, shadow-mode DAgger, Table I reproduction

Written 2026-11-26 from a read-only study of:
- `ntnu-arl/active-perception-RL-navigation` @ `051f59c` (2026-11-10). Only one code commit, `b42eef2` "Initial public release" (2025-09-29); later commits touch the README only.
- `ntnu-arl/aerial_gym_simulator` @ `f0d0f05` (2026-06-28).
- `sample-factory==2.1.1`, the latest on PyPI and what `pip install sample-factory` resolves to (it's unpinned upstream).
- The paper, arXiv 2602.01266v1 (`2602.01266v1.pdf` in this folder).

Nothing was installed or run against Isaac Gym. The checkpoint was inspected on CPU here. Clones are at `~/ece780/ext/` in WSL.
Paths below are relative to the active-perception repo unless prefixed `AG:` (Aerial Gym) or `SF:` (sample-factory).

**Notation:** "code" = what the released repo does, and that's what we must match. "paper" = what the paper says. Where they disagree, the code ran.

---

## 0. Executive summary

1. **One policy ships, plus the DCE.** `examples/pre-trained_network/default_network/` has three APPO checkpoints of a single run: `best_000038464_19693568_reward_542.014.pth` (used by all example scripts via `--load_checkpoint_kind=best`) and two "latest" ones at about 20.4M/20.6M env steps. The frozen DCE is `ros_inference/utils/ICRA_vae.pth`, byte-identical to `AG:aerial_gym/utils/vae/weights/ICRA_test_set_more_sim_data_kld_beta_3_LD_64_epoch_49.pth`. No other variants ship (no Static, no Active-without-grid, no Active+Grid without n_t).
2. **Variant: almost certainly Active+Grid+n_t, but verify it empirically.** The architecture (85-d obs vector + 21³ grid encoder) means Active+Grid(+n_t). The released reward contains the n_t term (`+ 100.0 * visited_voxles_diff`, `src/task/navigation_active_camera_task.py:546`). The paper says Active+Grid+n_t was the hardware-deployed policy, and the README calls this "the policy used in the work". However, the checkpoint's `config.json` records git hash `411cd44…`, which is **not** in the public history, so the code it was trained with is unverifiable. **Decisive check:** exploration % at 30 obstacles. Paper Table I: ~63% for +n_t vs ~43% for Active+Grid.
3. **Teacher deployment stack** (counted from the checkpoint):

   | component | params | notes |
   |---|---:|---|
   | DCE encoder (frozen VAE "dronet" encoder) | ~2.12 M | input depth 270×480 (upsampled from the 135×240 render), 64-d latent |
   | Grid encoder (3D IMPALA ResNet) | 73.0 k | 1×21³ → 16×3³ = 432 features |
   | MLP 517→256→128→64 (ELU) | 173.8 k | input = 85 normalized obs + 432 grid features |
   | GRU(64) | 25.0 k | single layer |
   | Action head | 0.8 k | 64→12 = 6 means + 6 state-dependent log-stds |
   | **Mapping** | (not a network) | ray-march 135×240 rays × 101 samples into a 121×81×61 global grid every step, then extract a rotated 21³ local crop |

   The trainable head (≈273 k) is *smaller* than DiffPhys's CNN+GRU (≈514 k). The deployment cost is in the DCE, the 3D convs and the mapping. That shapes how we tell the compression story (see §7).
4. **The policy can be loaded and stepped without Isaac Gym.** `ros_inference/enjoy_custom_net_static_camera_ros.py:NN_Inference_ROS` builds the SF actor-critic from a config plus checkpoint, with no sim. I also wrote a plain-PyTorch reimplementation (`teacher/ntnu_teacher.py`) that loads the same `state_dict` without importing SF. Its numerical-equivalence test against SF is in §3.4.
5. **Shadow-mode DAgger is simple here, because the grid is a property of the environment, not of the policy.** The env maintains the global occupancy map from whatever camera poses actually happened. So the teacher's grid in shadow mode is exactly `obs["observations_map"]`. The only teacher-private state is its **GRU hidden state** (plus the choice of previous action and DCE latent, discussed in §4).

---

## 1. What exactly is the policy? (checkpoint + config facts)

From `examples/pre-trained_network/default_network/config.json` and the checkpoint tensors:
- Algorithm: APPO (sample-factory 2.x), `async_rl=true`, `serial_mode=true`, batch 2048, rollout 32, recurrence 32, γ 0.98, λ 0.95, lr 1e-4 with KL-adaptive schedule, `normalize_input=true` (all keys), `normalize_returns=true`, `reward_scale=0.1`.
- `use_rnn=true`, `rnn_type=gru`, `rnn_size=64`, `nonlinearity=elu`, `actor_critic_share_weights=true`, `adaptive_stddev=true`, `continuous_tanh_scale=0` (unbounded Gaussian; clipping happens in the env).
- `encoder_mlp_layers_custom=[256,128,64]`, `encoder_conv_map_occupancy_architecture=resnet_impala_occupancy`, `decoder_mlp_layers=[]`.
- `best_*.pth`: train_step 38464, env_steps 19.69M, best reward 542. `.summary/0/events*` only covers 11.8M env steps over 2.65 h, so it looks like a partial log of a resumed run. Episode length in the log ends at ≈144 (max 151).
- Checkpoint pickle references only `numpy` scalar/dtype and `_codecs.encode` beyond torch tensors. It loads with `torch.load(weights_only=True)` after allowlisting those (see `teacher/ntnu_teacher.py`).

Exact forward pass (SF `ActorCriticSharedWeights` + the repo's `CustomEncoder`, `rl_training/train_aerialgym.py:211-246`, `rl_training/utils/encoder.py:51-101`):
```
obs  (85)       -> RunningMeanStd normalize: (x-μ)/sqrt(σ²+1e-5), clip ±5      [obs_normalizer...observations]
grid (1,21,21,21) raw values {0,1,2} -> per-voxel RunningMeanStd normalize, clip ±5 [obs_normalizer...observations_map]
grid_feat = ResNet3D(grid): [Conv3d(c→8,k3,p1), MaxPool3d(k3,s2,p1), 2×ResBlock(8)] → [16] → [16] → ELU → flatten (16·3·3·3 = 432)
   ResBlock = x + Conv(ELU(Conv(ELU(x))))   (pre-activation, 3×3×3, padding 1)
z = MLP(cat[obs_norm, grid_feat]) = Linear 517→256, ELU, →128, ELU, →64, ELU
h' = GRU(z, h)            (nn.GRU, 1 layer, hidden 64; output = h')
p = Linear(64→12)(h');  mean = p[:6];  log_std = p[6:];  std = clamp(exp(log_std), 1e-4, 1e4)
deterministic action = mean          (SF argmax_actions → distribution.means)
```

---

## 2. How observations are built (code ground truth)

**Timing:** control/render at 10 Hz, physics at 100 Hz (`num_physics_steps_per_env_step_mean=10`, `AG: base_sim_config dt=0.01`). Order inside `task.step(a)` (`src/task/navigation_active_camera_task.py:286-346`):
1. `transformed = action_transformation_function(a)`. Clamp to [-1,1]. Velocity ×1 m/s, with the xyz norm rescaled to ≤ 1 m/s. Yaw rate ×1 rad/s. Camera pitch ×π/3, camera yaw ×π/4.
2. `sim_env.step(transformed)`: 10 physics steps. `robot_actions` (a global tensor) := transformed action, in physical units.
3. Reward and crash computation (it uses the *previous* step's local grid `self.local_grid`).
4. Truncation if `sim_steps > episode_len_steps (150)`. **Success is evaluated only at truncation**: `‖target − pos‖ < 1 m` at the 151st step. Crash means contact force > 0.05 N. Timeout means truncated and not within 1 m.
5. `post_reward_calculation_step()`: reset done envs, then **render** (camera servo update + ray-cast depth + occupancy-map update, all in one warp kernel).
6. Encode depth with the DCE (`process_image_observation`), then build obs (`process_obs_for_task`).

**`observations` (85-d)**, `process_obs_for_task` at lines 358-386:

| idx | content | frame / notes |
|---|---|---|
| 0:3 | unit vector to goal | **vehicle frame** (yaw-only, `robot_vehicle_orientation`) |
| 3 | distance to goal (m) | unnormalized; SF's normalizer handles scale |
| 4, 5 | roll, pitch (rad) | `ssa(euler)` + U(−0.05, 0.05) noise, **resampled every step** |
| 6 | 0.0 | yaw deliberately zeroed |
| 7:10 | linear velocity | **body frame** (`robot_body_linvel`) |
| 10:13 | angular velocity | body frame |
| 13:19 | previous action | **transformed** (physical units), i.e. what was executed |
| 19:21 | camera pitch, yaw (rad) | `camera_orientation[:,0,1:3]`, current servo state |
| 21:85 | DCE latent (64) | **sampled** latent (`return_sampled_latent=True`), see §4.3 |

**Depth image:** warp ray-cast, 135×240, HFOV 87° (`src/config/sensor/sensor_config.py`), range 0.2–10 m, `calculate_depth=True` (z-depth, not range). It's normalized by 10: far out-of-range becomes 1.0, near out-of-range becomes −1.0. **Depth noise is OFF** (`sensor_noise.enable_sensor_noise=False`). Note that `apply_noise()` would crash if enabled, because it reads `std_a/std_b/std_c` that the config doesn't define. Camera mount pose is randomized per episode: ±(about 2.5 cm) translation and ±5° rotation (`randomize_placement=True`). Before the DCE, the image is nearest-interpolated to 270×480 (`vae_config.image_res`).

**Camera servo** (`src/sensors/warp/warp_sensor.py:update`): first-order lag `rate = clamp((target − actual)/τ, ±2π/3 rad/s)`, forward Euler at dt = 0.1. τ ~ U(0.2, 0.3) s, resampled per episode. Clamp pitch to ±π/3 and yaw to ±π/4. The paper says ±π/2 in sim; the code matches the hardware's ±60°/±45°.

**Occupancy grid** (`src/sensors/warp/warp_kernels/warp_camera_kernels.py:230-258` + `extract_centered_tensor`, task lines 414-442):
- A **global** per-env map, `occupancy_map[env, 121, 81, 61]` (float), spans the fixed world box [−6,6]×[−4,4]×[−3,3] m at 0.1 m (the "0.25 m" comment in `sensor_config.py` is wrong). Values: **0 = unknown, 1 = free, 2 = occupied**, merged with `atomic_max` so occupied wins.
- Every render, for **every pixel ray** (135×240): free space is marked at 101 evenly spaced points from the camera to `min(hit, 5 m)`. A hit closer than 10 m marks the hit voxel occupied. The paper says rays go to 3 m; the code uses 5 m. A **no-hit ray** (1000 m) gets its "occupied" mark clamped onto the map boundary voxel. That's harmless for the local grid unless the robot is near the box edge, but it does inflate exploration counts slightly.
- The map is zeroed only on episode reset (`warp_cam.reset_maps`, called from `warp_sensor.reset_idx`). It accumulates over the whole episode.
- **Local grid** = a 21³ crop at 0.1 m (2.1 m cube) centred on the robot, **rotated by the full robot attitude** (`robot_orientation`, not the yaw-only vehicle frame). It's sampled from the global map by nearest-neighbour (`round()`), with out-of-box indices clamped to the edge. The paper says the grid is in the vehicle frame `V`; the code uses the body frame. Raw values {0,1,2} go to the policy, which then normalizes them per voxel.
- Hardware (`ros_inference/enjoy_robot.py:127-132`) receives the grid from an external ROS `occupancy_node` (not in the repo) and remaps its codes {0,1,2} → {0,2,1}. So **there is no reference CPU/edge mapping implementation**. To profile the "mapping cost" for the report, we'll need our own (§7).

**Action space** (6-d, the policy's raw output space): `[vx, vy, vz, yaw_rate, cam_pitch, cam_yaw]`, mapped by the transform in step 1. On hardware (`ros_inference/enjoy_robot.py:main`), the speed cap is 1.5 m/s instead of 1.0, with an extra 0.3× scale and an EMA. Irrelevant to sim, but don't copy it.

---

## 3. How to load and step the teacher

### 3.1 Via sample-factory (reference path, needs SF + the repo's encoder registered)
Pattern from `NN_Inference_ROS` (no sim needed) or `SF: enjoy.py`:
```python
global_model_factory().register_encoder_factory(make_custom_encoder)  # from rl_training.train_aerialgym
cfg = load_from_checkpoint(parse_aerialgym_cfg(evaluation=True))      # --train_dir .../pre-trained_network --experiment default_network
actor_critic = create_actor_critic(cfg, obs_space, action_space); actor_critic.eval()  # eval() freezes the obs normalizer
ck = Learner.load_checkpoint(Learner.get_checkpoints(Learner.checkpoint_dir(cfg, 0), "best_*"), device)
actor_critic.load_state_dict(ck["model"])
h = torch.zeros(N, 64)
out = actor_critic(prepare_and_normalize_obs(actor_critic, obs), h)   # obs = {"observations": (N,85), "observations_map": (N,1,21,21,21)}
mean = actor_critic.action_distribution().means; h = out["new_rnn_states"]
h[done] = 0                                                            # reset per finished episode
```
Caveat: `SF: enjoy()` **samples** actions unless `--eval_deterministic=True`. The repo's example scripts don't pass that flag, so the demo videos fly the stochastic policy. The ROS deployment code uses the mean. **The paper doesn't say which mode Table I uses.** Evaluate both. That's cheap, and it tells us which teacher number we're distilling against.

### 3.2 Via our plain-PyTorch reimplementation (recommended for DAgger)
`teacher/ntnu_teacher.py`: `NTNUTeacher.from_checkpoint(path)` → `teacher(obs85, grid, h) -> (mean, log_std, h')`. No SF import, no `Learner`, frozen normalizer, works batched on GPU or CPU. It's the same weights, so it should be bit-for-bit (to float tolerance) equal to the SF path. That has to be **verified once on the sim machine** with `python -m teacher.check_against_sf` (§3.4).

### 3.3 Episode-boundary handling
Aerial Gym resets finished envs *inside* `step()` and returns the first obs of the new episode (`return_state_before_reset=False`). For every env where `terminated | truncated`, before the next forward: zero the teacher GRU state, zero the student GRU state, and remember that the env already zeroed `robot_prev_actions`. Note that obs index 13:19 reads `robot_actions` (the global executed action), **not** `robot_prev_actions`, and `robot_actions` is *not* zeroed on reset. So the first obs of an episode carries the last action of the previous episode. That's an upstream quirk the teacher was trained with. Keep it, and give the students the same input.

### 3.4 Equivalence check (to run on Eduardo's machine)
`teacher/check_against_sf.py` loads the checkpoint both ways, feeds 256 random-but-realistic observations for 50 recurrent steps, and asserts `max|Δmean| < 1e-5` and `max|Δh| < 1e-5`. If this fails, fix the reimplementation before any DAgger data is collected.

---

## 4. Where to hook DAgger, and shadow-mode details

### 4.1 Hook point
Don't go through SF's training loop. Write a driver like `SF: enjoy.py` that owns the env directly:
```python
env = task_registry.make_task("navigation_active_camera_task", num_envs=N, headless=True)   # after registering configs as in rl_training/enjoy_aerialgym_30obstacles.py
obs, *_ = env.reset()
hT = zeros(N,64); hS = student.init_state(N)
for t in range(T):
    o = snapshot(obs, env)                 # CLONE everything you keep: task_obs tensors are reused/overwritten in place
    aT, _, hT = teacher(o["observations"], o["observations_map"], hT)     # label = mean (raw policy space, pre-clamp)
    aS, hS    = student(student_inputs(o), hS)
    exec = where(use_teacher_mask, aT, aS)  # β-mixture per env-episode (see 4.4)
    buffer.add(o, label=aT, exec=exec, done_prev=done)
    obs, rew, term, trunc, info = env.step(exec)
    done = term | trunc;  hT[done] = 0;  hS[done] = 0
```
`snapshot` should store, per step: the 85-d obs (fp32); the raw grid as **uint8** (9.3 kB); the depth image downsampled to the largest student resolution we'll train (e.g. 64×36 or 96×54, fp16; keep the 135×240 original only for a small validation shard); the DCE latent **mean** (§4.3); the label; the executed action; and episode/step ids. A 1M-sample buffer at 64×36 comes to about 15 GB on disk. Use chunked `.npy` memmaps.

### 4.2 Why shadow mode is consistent here
The teacher's grid is a function of the **trajectory and camera poses actually executed**, and those are already in `obs["observations_map"]`. That's exactly the grid the teacher would hold if it had been flying this trajectory itself: same ray-cast rule, same accumulation, same reset. There's no separate mapper to run. What's teacher-private:
- **GRU hidden state**: always step the teacher on every env step, including steps where the student acts, and reset it on episode boundaries.
- **Previous-action input (obs 13:19)**: in shadow mode this is the *executed* action, i.e. the student's when the student is driving. That's the right choice. It's part of the true state, since the servo and velocity controller respond to what was executed, and the teacher must label the state the student is actually in. Don't substitute the teacher's own previous proposal.
- **Camera actions**: the teacher's camera labels are valid targets, but the camera that rendered the current image followed the *student's* commands. That's inherent to DAgger with an active sensor. It's fine, but expect camera-action imitation to be harder (and possibly multi-modal) than velocity imitation. Track per-dimension losses.

### 4.3 Determinism of the teacher label
The env feeds the teacher a **sampled** DCE latent: z = μ + σ·ε, fresh noise every step (`vae_config.return_sampled_latent=True`). For labels, decide once and use it in eval too:
- (a) Keep the sampled latent. That matches training, but labels then carry DCE noise.
- (b) Set `return_sampled_latent=False` (use μ) for both eval and labelling. Labels are deterministic, but slightly off the training distribution.

Recommendation: run Table I at 30 obstacles under (a) and (b). If success differs by less than the CI, use (b). Either way, also store μ so students can use it.

### 4.4 Schedule and training (defaults, adjust with evidence)
- Iteration 0: teacher-only rollouts (β = 1), about 200k samples, to train the student with BC. That doubles as the **BC baseline** for SPEC §10.4.
- Iterations 1…K: β_k = 0.5^k per env-episode (whole episode driven by one policy, so recurrent student states are always on-policy within an episode). Relabel *everything* with the teacher mean, aggregate, retrain (warm start). Stop when student success plateaus on the eval harness.
- Recurrent training: sample windows of L = 32 steps (matches APPO's recurrence). Burn in the hidden state on the first 8 steps without loss, then compute the loss on the remaining 24. Reset h at episode starts inside a window (mask `done_prev`). Loss: MSE on the 6 action means in **raw policy space**, optionally weighted by teacher 1/std². Separate velocity vs camera loss logging.
- Budget reference: Xing used about 5M samples. Start with about 1M total at our scale and report it.

---

## 5. Reproducing Table I (environment + eval config)

| setting | value (code) | note |
|---|---|---|
| env configs | `src/config/env/env_active_camera_with_{10,20,30}obstacles.py` | These are what the `enjoy_*obstacles.py` scripts register. **Panels OFF, top wall OFF**, objects = 10/20/30. The training env (`env_active_camera_with_obstacles.py`) has 35 objects + 3 panels + top wall. |
| 0 obstacles | **no config ships** | Create `env_active_camera_with_0obstacles.py`: copy the 10-obstacle one with `num_assets = 0`. Check that AssetManager accepts 0; otherwise set `include_asset_type["objects"]=False`. |
| corridor size | random per episode: x ∈ [10,12], y ∈ [5,8], z ∈ [4,6] m (from `lower/upper_bound_min/max`) | |
| start / goal | start ratio x ∈ [0.1,0.2], y,z ∈ [0.15,0.85], yaw ∈ U(−π/2, π/2); goal ratio x ∈ [0.90,0.94], y,z ∈ [0.1,0.9] | `active_camera_quad_config.py:init_config`, task `target_min/max_ratio` |
| episode | 150 env steps at 10 Hz; truncates when `sim_steps > 150` → **15.1 s** | Paper says 10 s, code says 15.1 s. Use the code. |
| success / crash / timeout | success = within 1 m **at truncation** (not "touched the goal"); crash = contact > 0.05 N (episode ends); timeout = truncated and not within 1 m | `task.step` lines 308-330 |
| exploration % | Paper: voxels that went unknown→known ÷ "total environment volume", at 30 obstacles. Code's internal `visited_voxles` divides by the **whole 121×81×61 box**, which is bigger than the sampled corridor. | Compute it ourselves *before* the reset zeroes the map: `old_visited_voxles` in the task holds the last pre-reset value. Better: count known voxels inside the episode's env bounds ÷ voxels inside the bounds. Report both definitions. |
| disturbances | 5% chance per step of a random wrench up to [4.75 N, 4.75 N, 4.75 N, 0.03 Nm…] | `active_camera_quad_config.py:disturbance`. Leave on: this is what the paper's eval had. |
| controller randomization | Lee velocity controller gains sampled between `K_*_min/max` | `src/config/controller/controller_config.py` |
| curriculum | min 49 / max 50 ⇒ always all obstacles | The curriculum also prints rolling success/crash/timeout every 2048 episodes. That's handy as a cross-check, but **don't use it as the harness**. |
| episodes per cell | **≥ 1024** per obstacle count for the teacher (Wilson 95% CI ≈ ±1.4 pp at p = 0.95) | Use fixed seeds: `task_config.seed`, plus `torch.manual_seed` before reset. Episodes are generated by resets inside a vectorized env, so record the seed, `num_envs` and episode index. Changing `num_envs` changes which episodes you get. |

Paper Table I (30 obstacles, success/timeout/crash): Static 65.3/2.3/32.4 · Static+Grid 85.5/9.7/4.8 · Active 83.2/0.5/16.3 · Active+Grid 95.4/2.0/2.6 · **Active+Grid+n_t 94.3/2.8/2.9, exploration 63.4%**. Full table is on p.6 of the PDF.

**Harness design:** one script, `eval/run_eval.py --policy {teacher,student:<ckpt>} --obstacles 0 10 20 30 --episodes 1024 --seed 0 --num_envs 128 --deterministic {0,1}`. It writes a per-episode CSV (outcome, time-to-goal, path length, avg/peak speed, exploration fraction (both definitions), min obstacle distance if cheap), then aggregates with Wilson CIs. Count only episodes that **start** after the harness begins (discard the env's initial partial batch semantics) and stop at exactly N completed episodes per cell.

---

## 6. Pascal 8 GB card: expectations and install gotchas

**Hardware support:** Isaac Gym Preview 4 supports Pascal (≥ 8 GB VRAM, driver ≥ 470). Warp 1.0.0 supports sm_61. Spec says Eduardo already has the sim running.

**Memory budget per env (rough, to be measured):**
- Global occupancy map: 121·81·61·4 B = **2.4 MB/env** (float32), so 256 envs ≈ 0.6 GB.
- Depth: 135·240·4 B = 0.13 MB/env. DCE input after upsample: 270·480 = 0.5 MB/env. **DCE activations** (first conv 32×135×240 fp32 ≈ 4 MB/env) dominate transiently: ≈1 GB at 256 envs.
- Ray-march: 135·240·101 ≈ 3.3 M atomic ops per env per step. This is the compute hog.
- **Guess:** 128–256 envs fit in 8 GB for eval and data collection; 512 is borderline; the paper trained with 1024 on a 48 GB A6000. The A6000 log shows about 1.2k env-steps/s during training (sampling + learning). On a GTX-10xx, eval-only throughput is plausibly a few hundred to about 1k env-steps/s. **Measure first** (`examples/example.py`-style loop, headless, `num_envs` ∈ {64,128,256}), then budget. At 500 steps/s, one Table I cell (1024 eps × 151 steps) takes about 5 min, and 1M DAgger samples take about 35 min of sim time plus training.

**Install gotchas:**
1. Python **3.8** conda env (`conda create -n aerialgym python=3.8`). The AG docs suggest PyTorch 1.13.1 + CUDA 11.7 (fine on Pascal). Our student/teacher code is written to run on 1.13+, so avoid newer-only APIs there.
2. **`isaacgym/python/isaacgym/gymutil.py` line 337:** change `args = parser.parse_args()` to `args, _ = parser.parse_known_args()`. Otherwise Isaac Gym's argparse swallows SF's CLI flags.
3. `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib` (libpython3.8). `export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` if you hit "rgbImage buffer error 999".
4. `urdfpy` must be installed **from source** (AG docs). The pip release mishandles cylinder meshes. `pytorch3d` comes from its conda channel and is fragile; match it to the torch/CUDA build.
5. Pins: `numpy==1.23`, `warp-lang==1.0.0`. The repo's `setup.py` also wants `shimmy==0.2.1`. `sample-factory` is unpinned, which means 2.1.1 (Python ≥ 3.8 OK).
6. The task file does `from gym.spaces import Dict, Box`, so the **legacy `gym` package** must be installed alongside `gymnasium`.
7. The example `.sh` scripts hard-code `$HOME/workspaces/active-perception-RL-navigation` and run `python3 -m rl_training.enjoy_…`. Run them from the **repo root** (`rl_training/` has no `__init__.py`; it relies on CWD being on `sys.path`). Pass `--train_dir=<repo>/examples/pre-trained_network --experiment=default_network`.
8. The `enjoy_*obstacles.py` scripts use the **example** task config (`num_envs=16`, `headless=False`). On a headless box, set `headless=True` or pass `headless` to `make_task`, otherwise the viewer creation fails.
9. `sensor_noise.enable_sensor_noise=True` would crash (undefined `std_a/b/c`). If we ever want the paper's depth noise, we'll have to add those fields. **Not tonight. Ask first**, since it changes the eval distribution relative to the shipped config.
10. Isaac Gym must be imported before torch (`import isaacgym` first). The enjoy scripts already do this.

---

## 7. Deviations / surprises worth carrying into the report

- **Code vs paper** (we use code): episode 15.1 s vs 10 s; free-space ray-cast to 5 m vs 3 m; camera limits ±60° pitch / ±45° yaw vs ±90°; depth noise off vs on; local grid rotated by full attitude vs vehicle frame; collision penalty uses a 7³ cube of occupied/unknown voxels vs a sphere; eval envs have no panels and no top wall.
- **Compression framing:** the DCE (2.1 M params, 270×480 input) plus the 3D ResNet plus the online mapping are the heavy parts. The 273 k-param MLP+GRU head is not. A "DiffPhys-sized" CNN+GRU (≈514 k params, but on 16×12 input, so roughly 2 MMAC) is far cheaper **in FLOPs and pipeline** while being *larger* in params. So report **MACs and latency, including grid construction**, as the primary cost axes, with params secondary.
- **Mapping cost needs our own implementation:** the sim's grid lives inside a fused warp render kernel, and hardware uses an unreleased ROS node. For the cost breakdown, implement a standalone ray-march grid builder (batch 1, CPU, same rule: 101 samples to min(hit, 5 m), 0.1 m voxels, plus the rotated 21³ crop) and time it. Optionally also time a downsampled-ray variant, since 32k rays/frame is far more than a real mapper would use.

---

## 8. Day-one plan for Eduardo's machine (concrete)

1. **(30 min) Sanity:** `nvidia-smi`; run `examples/example_30obstacles.sh` headless (patch `headless=True` in `navigation_active_camera_task_config_example.py` or override it). Confirm the drone flies. Record VRAM and steps/s at num_envs = 16/64/128/256.
2. **(30 min) Teacher equivalence:** copy our `teacher/` folder over and run `python -m teacher.check_against_sf --ckpt <best_*.pth>`. It must pass.
3. **(1–2 h) Eval harness v0:** `eval/run_eval.py` on the teacher, 30 obstacles, 256 episodes, deterministic vs stochastic. Compare to 94.3/2.8/2.9. Then the full 0/10/20/30 × 1024 episodes.
4. **(1 h) DAgger smoke:** drop in `distill/` (trainer + buffer, already unit-tested with the mock env). Run 10k teacher-driven samples into the buffer, train the DiffPhys-sized student for 1 epoch, run its eval for 64 episodes. Goal: the pipeline runs end to end. Success rate doesn't matter yet.
5. **Then** the Stage B exit check: a teacher-architecture student (same 85 + grid inputs, learned from scratch) should approach the teacher. That validates labels and recurrence handling before any shrinking.
