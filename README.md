# Visuomotor Policy Distillation for Resource-Constrained Autonomous Drone Navigation

Distilling a **2.40M-parameter** active-perception RL quadrotor policy with online 3D voxel mapping into a **516k-parameter, map-free CNN–GRU student** with camera-angle FiLM conditioning and differentiable-physics fine-tuning. Evaluated zero-shot across **1,096 paired flights** in Microsoft AirSim, the student cuts single-thread CPU latency by **358×** (`200.6 ms` → `0.56 ms` per 10 Hz step) while retaining **97%** of the teacher's aggregate navigation success.

- **Final IEEE Report:** [report_ieee/group_report/FINAL/main.pdf](report_ieee/group_report/FINAL/main.pdf)
- **Final Presentation Slides:** [ECE 780 Project Presentation FINAL.pdf](ECE%20780%20Project%20Presentation%20FINAL.pdf)

---

## Key Results

### Onboard CPU Compute (Single-Thread, 10 Hz Control Loop)

| Policy | Parameters | MACs / Step | Median Latency (1 CPU Thread) | 10 Hz Budget (100 ms) |
| :--- | :---: | :---: | :---: | :---: |
| **RL Teacher** *(Malczyk et al., 270×480 VAE + 21³ 3D map)* | 2.40M | 382.2M | 200.6 ms *(190.0 ms mapping)* | 200.6% *(misses deadline)* |
| **FiLM+DP v2 Student** *(12×16 max-pool + 3×3 median + GRU)* | **515.9k** *(4.65×)* | **1.46M** *(262×)* | **0.56 ms** *(358× faster)* | **0.6%** *(99.4% CPU free)* |

<p align="center">
  <img src="report_ieee/figs/fig1_cpu_latency.png" width="540" alt="Single-thread CPU latency comparison" />
</p>

### Zero-Shot Paired AirSim Evaluation (85 Fixed-Seed Flights per Policy)

All students were trained in **Aerial Gym** and fine-tuned in a lightweight **PyTorch differentiable physics surrogate** with **zero AirSim training data**.

| Zero-Shot AirSim Regime | $N$ | Teacher (2.40M) | DAgger-r4 (515k) | DP v1 (515k) | FiLM+DP v1 (516k) | FiLM+DP v2 (516k, +Med) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard Corridor (30 obs) | 15 | **100.0%** | 86.7% | **100.0%** | 86.7% *(100% w/ med)* | 93.3% *(0 crashes)* |
| Dense Clutter (50 obs + 3 panels) | 12 | **91.7%** | 58.3% | 66.7% | 66.7% | **83.3%** |
| Extreme Clutter (80 obs + 5 panels) | 10 | **60.0%** | 10.0% | 30.0% | 30.0% | **40.0%** |
| Dynamic Obstacles (18 stat. + 10 mov.) | 10 | **50.0%** | **50.0%** | **50.0%** | 40.0% | **50.0%** |
| 2× High Speed (2.0 m/s, 30 obs) | 10 | 80.0% | 20.0% | 80.0% | **100.0%** | 70.0% |
| Open-Sky Outdoor (no walls/ceiling) | 10 | 60.0% | 60.0% | **90.0%** | **90.0%** | **90.0%** *(0 crashes)* |
| RealSense D455 Noise (+3×3 Med) | 10 | 90.0% | **100.0%** | **100.0%** | 90.0% | 90.0% |
| Blind 90° L-Turn (16 obs) | 8 | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **Aggregate (85 Flights)** | **85** | **80.0%** | 61.2% | **77.6%** | 75.3% | **77.6%** |
| Crashes / Timeouts \| Std. 30 $\mathrm{TV}_{\text{nav}}$ | — | 9 / 8 \| 0.218 | 28 / 5 \| 0.247 | 19 / 0 \| **0.059** | 21 / 0 \| 0.061 | **16** / 3 \| 0.074 |

- **97% aggregate retention** (`77.6%` vs. `80.0%`) at **358× lower CPU latency**.
- Surpasses the teacher in **open-sky outdoor flight** (`90%` vs. `60%`), at **2.0 m/s high speed** (`100%` vs. `80%` with FiLM+DP v1), and on **command smoothness** (`3–3.7×` lower step-to-step navigation jitter).
- Removing the static 3D voxel map eliminates phantom-wall latching from noisy depth pixels and moving obstacles; adding a `0.06 ms` 3×3 median filter restores all policies from `0%` to `90–100%` under simulated RealSense D455 noise.

<p align="center">
  <img src="report_ieee/figs/fig2_ablations.png" width="840" alt="Single-component ablations and paired speed sweep" />
</p>

---

## Method Overview

1. **Compact Recurrent Architecture (`515k`–`516k` params):** Replaces the teacher's `270×480` depth VAE and `21×21×21` 3D occupancy grid with an inverted, max-pooled `12×16` depth encoder (`1→32→64→128` CNN), a `12`-d body-frame state projection, and a `192`-unit GRU predicting `[vx, vy, vz, yaw_rate, cam_pitch, cam_yaw]`.
2. **Imitation Distillation (BC + 4-Round DAgger):** Distills the pretrained active-perception teacher (`malczyk_reinforcement_2026`) in Aerial Gym across 4 DAgger rounds (`DAgger-r4`) to teach recovery from off-center student states.
3. **Differentiable-Physics Fine-Tuning & FiLM:** Fine-tunes `DAgger-r4` for ~10 minutes on a single GPU in a vectorized PyTorch flight/ray-box depth simulator (`0.4^Δt` temporal gradient attenuation) optimizing goal progress, obstacle clearance, command smoothness, and DAgger anchoring.
   - **FiLM Camera Conditioning (`+576` zero-init params):** Modulates CNN visual features by gimbal pitch and yaw before GRU fusion (`FiLM+DP v1`).
   - **Learned Clutter Braking (`FiLM+DP v2`):** Scales target speed smoothly with minimum obstacle clearance during training, raising dense-clutter success from `66.7%` to `83.3%` and cutting total crashes by `43%` vs. `DAgger-r4`.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `diffphys_finetune/` | Vectorized PyTorch differentiable flight/depth surrogate (`surrogate_env.py`), FiLM student (`film_student.py`), and fine-tuning trainer (`train_diffphys.py`) |
| `airsim_ntnu/` | Zero-shot Microsoft AirSim 1.8.1 evaluation harness (`runner.py`), unified policy wrappers (`policies.py`), single-thread CPU benchmark (`benchmark_cpu.py`), and figure scripts |
| `third_party/eduardo_distill/` | Compact `515k` CNN–GRU student definition and depth/state observation utilities |
| `teacher/`, `students/`, `distill/`, `eval/` | Standalone PyTorch reimplementation of the NTNU teacher, student model zoo, sim-agnostic DAgger trainer, and Wilson-CI evaluation utilities |
| `checkpoints/` | Trained student checkpoints (`eduardo/` BC & DAgger-r4, `finetuned/` DP v1, FiLM+DP v1, FiLM+DP v2, plus Stage 0 DiffPhysDrone policies) |
| `results/airsim_ntnu/` | Paired AirSim evaluation logs (`.json`, `.csv`) across all 8 stress regimes, ablations, speed sweeps, and CPU benchmarks |
| `report_ieee/group_report/FINAL/` | Final 6-page IEEEtran LaTeX report source (`main.tex`, `references.bib`, figures) and compiled `main.pdf` |
| `figs/` | Generated plots for the report and technical write-ups |
| `tests/` | Unit tests for the teacher, distillation loop, and AirSim evaluation wrappers |
| `scripts/` | Experiment launchers, ablation runners, and plotting scripts |

---

## Quickstart

### 1. Run Unit Tests
```bash
python -m pytest -q tests
```

### 2. Benchmark Single-Thread CPU Compute
```bash
python airsim_ntnu/benchmark_cpu.py
```

### 3. Differentiable-Physics Fine-Tuning (PyTorch, 1 GPU)
```bash
# DP v1 (base student, 350 updates)
python diffphys_finetune/train_diffphys.py --iters 350 --out checkpoints/finetuned/student_dp.pt

# FiLM+DP v1 (camera-angle FiLM, 350 updates)
python diffphys_finetune/train_diffphys.py --use_film --iters 350 --out checkpoints/finetuned/student_film_dp.pt

# FiLM+DP v2 (dense clutter + clearance-aware braking + residual noise, 400 updates)
python diffphys_finetune/train_diffphys.py --use_film --iters 400 --n_obs 80 --r_safe 0.46 --post_median_noise --film_lr_mult 5.0 --out checkpoints/finetuned/student_v2_film1ch.pt
```

### 4. Zero-Shot AirSim Evaluation
With Microsoft AirSim 1.8.1 (`Blocks`) running and `airsim_ntnu/airsim_settings.json` configured:
```bash
python airsim_ntnu/runner.py --mode eval --preset standard --obstacles 30 --episodes 15 --policies teacher,dagger_r4,student_dp,student_film_dp,student_v2_film1ch
```

### 5. Regenerate Report Figures
```bash
python airsim_ntnu/plot_ieee_report.py
```

---

## References
- G. Malczyk, M. Kulkarni, and K. Alexis, *"Reinforcement Learning for Active Perception in Autonomous Navigation,"* ICRA 2026.
- Y. Zhang et al., *"Learning Vision-Based Agile Flight via Differentiable Physics,"* Nature Machine Intelligence, 2025.
- S. Ross, G. Gordon, and D. Bagnell, *"A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning,"* AISTATS 2011.
- E. Perez et al., *"FiLM: Visual Reasoning with a General Conditioning Layer,"* AAAI 2018.
