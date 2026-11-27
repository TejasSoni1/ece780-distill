#!/usr/bin/env bash
# Stage 0 overnight queue (sequential: measured 2 concurrent runs drop each from ~3.8 to ~2.15 it/s).
# Safe to re-run after a crash/reboot: finished runs (DONE/NAN) are skipped, unfinished ones auto-resume.
#   tmux new -d -s stage0 'bash /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/overnight_queue.sh'
S=/mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/launch_run.sh
CFG=configs/single_agent.args   # master's single-agent config, unmodified

# Run A: reference Diff+GRU, default config (grad_decay 0.4 -> alpha=0.92/s), full paper budget 50k it = 4.8e8 sim steps
bash $S A_seed0 $CFG --seed 0
# Run B: identical except vanilla BPTT (alpha=0 -> grad_decay 1.0). Same cosine schedule (num_iters 50000),
# stopped at 20k it = 1.92e8 sim steps (paper's BPTT curve in Fig. 6c is flat at ~-9 to -10 well before this).
bash $S B_bptt_seed0 $CFG --seed 0 --grad_decay 1.0 --stop_iter 20000
# Run A, second seed (runs after B; ends by morning at measured throughput)
bash $S A_seed1 $CFG --seed 1
echo "queue finished $(date -Is)"
