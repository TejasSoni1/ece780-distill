# ECE780 project: distilling an active-perception RL navigation policy into small students

Project plan: [SPEC.md](SPEC.md) (v2). Current status: [MORNING_REPORT.md](MORNING_REPORT.md). Stage 0 results write-up: [RESULTS.md](RESULTS.md).

| path | what |
|---|---|
| `teacher/` | NTNU active-perception teacher re-implemented in plain PyTorch (`ntnu_teacher.py`), checked against sample-factory (`check_against_sf.py`) |
| `students/` | student model zoo (teacher-arch, grid MLP, no-grid DCE, DiffPhys-style CNN+GRU) |
| `distill/` | sim-agnostic DAgger (shadow-mode teacher), env interface, mock env, Aerial Gym adapter (untested) |
| `eval/` | episode-exact evaluation harness with Wilson CIs |
| `tests/` | `python -m pytest -q tests` (CPU, mock env) |
| `scripts/` | overnight launcher/queue/watchdog for DiffPhysDrone, plotting, cost table |
| `third_party/diffphysdrone_patches/` | our patches on top of DiffPhysDrone `master@2719361` (`git am` them) |
| `results/runs/` | Stage 0 metrics (`metrics.csv` every 25 iters), args and launch logs |
| `checkpoints/` | trained DiffPhysDrone policies (A = decayed gradients, B = vanilla BPTT) |
| `figs/` | figures |
| `demo/` | AirSim demo of the trained DiffPhysDrone policies |

Decisions log: [DECISIONS.md](DECISIONS.md). Run log: [EXPERIMENTS.md](EXPERIMENTS.md). Aerial Gym bring-up plan: [AERIAL_GYM_PLAN.md](AERIAL_GYM_PLAN.md).
