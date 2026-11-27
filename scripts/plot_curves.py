#!/usr/bin/env python
"""Plot Stage-0 reward curves (reward = -training loss, as in DiffPhysDrone Fig. 6b) for runs A vs B.

Reads <run_dir>/metrics.csv written by our patched main_cuda.py (one row per 25 iterations).

Usage (inside WSL, env `diffphys`):
    python /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/plot_curves.py            # auto: ~/ece780/runs/*
    python plot_curves.py --runs ~/ece780/runs/A_seed0 ~/ece780/runs/B_noDecay_seed0 --out curves.png

Caveat: the logged loss is the *code's* total loss (paper's 4 terms with the code's coefficients, plus
the velocity-estimate MSE and the always-on ground-affinity term). The paper does not say exactly which
quantity Fig. 6b plots, so the reference lines are a qualitative anchor, not a like-for-like target.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAPER_REFS = {"Diff+GRU (paper) -5.15": -5.15, "PPO+GRU (paper) -5.92": -5.92}


def label_for(run_dir):
    name = os.path.basename(os.path.normpath(run_dir))
    status = "done" if os.path.exists(os.path.join(run_dir, "DONE")) else \
        "NaN" if os.path.exists(os.path.join(run_dir, "NAN")) else "running/stopped"
    return f"{name} ({status})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run dirs (default: all dirs under ~/ece780/runs with a metrics.csv)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                  "figs", "stage0_reward_curves.png"))
    ap.add_argument("--smooth", type=int, default=20, help="rolling-mean window in CSV rows (1 row = 25 iters)")
    ap.add_argument("--ymin", type=float, default=-12)
    args = ap.parse_args()

    runs = args.runs or sorted(d for d in glob.glob(os.path.expanduser("~/ece780/runs/*"))
                               if os.path.exists(os.path.join(d, "metrics.csv")))
    if not runs:
        raise SystemExit("no runs with metrics.csv found")

    fig, (ax_r, ax_s) = plt.subplots(1, 2, figsize=(13, 4.8))
    for rd in runs:
        df = pd.read_csv(os.path.join(rd, "metrics.csv"))
        # A resumed run can repeat a few iterations; keep the last occurrence of each iter.
        df = df.drop_duplicates("iter", keep="last").sort_values("iter")
        x = df["sim_steps"] / 1e8
        reward = (-df["loss"]).rolling(args.smooth, min_periods=1).mean()
        succ = df["success"].rolling(args.smooth, min_periods=1).mean()
        line, = ax_r.plot(x, reward, label=label_for(rd), lw=1.6)
        ax_r.plot(x, -df["loss"], color=line.get_color(), alpha=0.15, lw=0.8)
        ax_s.plot(x, succ, color=line.get_color(), label=label_for(rd), lw=1.6)
        tail = -df["loss"].tail(40).mean()
        print(f"{rd}: iters={int(df['iter'].iloc[-1])} sim_steps={df['sim_steps'].iloc[-1]:.3e} "
              f"wall={df['wall_s'].iloc[-1] / 3600:.2f}h final_reward(last 1k it)={tail:.3f} "
              f"train_success(last 1k it)={df['success'].tail(40).mean():.3f}")

    for (name, y), ls in zip(PAPER_REFS.items(), ["--", ":"]):
        ax_r.axhline(y, color="k", ls=ls, lw=1, label=name)
    ax_r.set_xlabel("Simulation steps (x1e8)")
    ax_r.set_ylabel("Reward (negative training loss)")
    ax_r.set_ylim(args.ymin, max(-4.0, ax_r.get_ylim()[1]))
    ax_r.set_title("DiffPhysDrone single-agent: reward vs sim steps")
    ax_r.legend(fontsize=8, loc="lower right")
    ax_r.grid(alpha=0.3)

    ax_s.set_xlabel("Simulation steps (x1e8)")
    ax_s.set_ylabel("Training-batch success (no collision over rollout)")
    ax_s.set_ylim(0, 1)
    ax_s.set_title("Training success rate")
    ax_s.legend(fontsize=8, loc="lower right")
    ax_s.grid(alpha=0.3)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("wrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
