"""Generate presentation-ready comparison plots from AirSim NTNU batch evaluation JSONs."""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.harness import wilson

STYLES = {
    "teacher":   {"label": "NTNU RL Teacher (Active+Grid+n_t, 2.40M, 382 MMAC)", "color": "#2b83ba", "marker": "o", "ls": "-"},
    "dagger_r4": {"label": "Distilled Student DAgger-r4 (515k, 1.46 MMAC, no-grid)", "color": "#2ca25f", "marker": "s", "ls": "-"},
    "bc":        {"label": "Distilled Student BC (515k, 1.46 MMAC, no-grid)", "color": "#fdae61", "marker": "^", "ls": "--"},
}

# Paper Table I reference (Aerial Gym, 2602.01266v1)
PAPER_ACTIVE_GRID_NT = {0: 99.9, 10: 97.4, 20: 96.0, 30: 94.3}
PAPER_ACTIVE_NOGRID  = {0: 99.7, 10: 92.5, 20: 86.4, 30: 83.2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_json", help="Path to results/airsim_ntnu/eval_*.json")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "figs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.eval_json) as f:
        data = json.load(f)

    obs_vals = sorted({r["n_obstacles"] for r in data})
    pols = [p for p in ("teacher", "dagger_r4", "bc") if any(r["policy"] == p for r in data)]

    # 1. Success Rate & Exploration vs Obstacle Count (2-panel figure)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    for p in pols:
        st = STYLES[p]
        ys, lo_err, hi_err, exps = [], [], [], []
        for obs in obs_vals:
            sub = [r for r in data if r["policy"] == p and r["n_obstacles"] == obs]
            n = len(sub)
            k = sum(r["outcome"] == "success" for r in sub)
            prob, lo, hi = wilson(k, n)
            ys.append(prob * 100.0)
            lo_err.append((prob - lo) * 100.0)
            hi_err.append((hi - prob) * 100.0)
            exps.append(np.mean([r["exploration_bounds"] for r in sub]) * 100.0)
        ax1.errorbar(obs_vals, ys, yerr=[lo_err, hi_err], label=st["label"],
                     color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=2.4, capsize=4, markersize=7)
        ax2.plot(obs_vals, exps, label=st["label"],
                 color=st["color"], marker=st["marker"], linestyle=st["ls"], lw=2.4, markersize=7)

    # Paper reference curves
    ax1.plot(obs_vals, [PAPER_ACTIVE_GRID_NT[o] for o in obs_vals], ":", color="#2b83ba", alpha=0.55, lw=1.6,
             label="Paper Table I: Active+Grid+n_t (Aerial Gym)")
    ax1.plot(obs_vals, [PAPER_ACTIVE_NOGRID[o] for o in obs_vals], ":", color="#d7191c", alpha=0.55, lw=1.6,
             label="Paper Table I: Active no-grid RL (Aerial Gym)")

    ax1.set_title("Zero-Shot AirSim Navigation Success vs. Obstacle Density", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Number of 3D Obstacles in Corridor", fontsize=10.5)
    ax1.set_ylabel("Success Rate (% with 95% Wilson CI)", fontsize=10.5)
    ax1.set_xticks(obs_vals)
    ax1.set_ylim(0, 108)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.2, loc="lower left")

    ax2.set_title("Active Perception: Corridor Exploration Volume", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Number of 3D Obstacles in Corridor", fontsize=10.5)
    ax2.set_ylabel("Corridor Volume Explored (%)", fontsize=10.5)
    ax2.set_xticks(obs_vals)
    ax2.set_ylim(0, 90)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.2, loc="lower left")

    plt.tight_layout()
    out1 = os.path.join(args.out_dir, "airsim_ntnu_success_and_exploration.png")
    plt.savefig(out1)
    plt.close(fig)
    print("Wrote", out1)

    # 2. Retention vs CPU Latency (1-thread batch-1 benchmark incl. occupancy mapping)
    bench_path = os.path.join(os.path.dirname(os.path.abspath(args.eval_json)), "cpu_cost_breakdown.json")
    bench = json.load(open(bench_path)) if os.path.exists(bench_path) else None

    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=180)
    offsets = {"teacher": (-110, -28), "dagger_r4": (14, 10), "bc": (14, -24)}
    for p in pols:
        sub = [r for r in data if r["policy"] == p and r["n_obstacles"] > 0]
        if not sub:
            sub = [r for r in data if r["policy"] == p]
        suc = 100.0 * sum(r["outcome"] == "success" for r in sub) / max(1, len(sub))
        if bench is not None:
            lat = bench["teacher"]["latency_ms"]["end_to_end_with_fast_map"] if p == "teacher" else bench["student_dagger_r4"]["latency_ms"]["end_to_end"]["median"]
        else:
            lat = float(np.median([r["median_step_ms"] for r in sub]))
        st = STYLES[p]
        ax.scatter([lat], [suc], s=220, color=st["color"], marker=st["marker"], edgecolors="black", linewidths=1.2,
                   label=f"{st['label']} ({lat:.2f} ms, {suc:.1f}%)", zorder=5)
        ax.annotate(f"{p}\n{lat:.2f} ms | {suc:.1f}%", (lat, suc), textcoords="offset points",
                    xytext=offsets.get(p, (10, 0)), fontsize=9, fontweight="bold")
    if bench is not None:
        t_sub = [r for r in data if r["policy"] == "teacher" and r["n_obstacles"] > 0]
        t_suc = 100.0 * sum(r["outcome"] == "success" for r in t_sub) / max(1, len(t_sub))
        lat_ex = bench["teacher"]["latency_ms"]["end_to_end_with_exact_map"]
        ax.scatter([lat_ex], [t_suc], s=180, facecolors="none", edgecolors="#2b83ba", marker="o", linewidths=2.2,
                   label=f"Teacher w/ exact Warp-equiv mapping ({lat_ex:.1f} ms, 378x slower)", zorder=4)
        ax.annotate(f"teacher (exact map)\n{lat_ex:.1f} ms", (lat_ex, t_suc), textcoords="offset points",
                    xytext=(-125, -34), fontsize=8.5, color="#2b83ba")
    ax.axvline(100.0, color="#d7191c", linestyle="--", lw=1.6, alpha=0.8, label="10 Hz real-time budget (100 ms)")
    ax.set_xscale("log")
    ax.set_xlim(0.3, 350.0)
    ax.set_title("AirSim Cluttered-Corridor Success (10–30 obs) vs. 1-Thread CPU Step Latency", fontsize=11, fontweight="bold")
    ax.set_xlabel("Median Single-Thread CPU Latency per Step (ms, log scale)", fontsize=10.5)
    ax.set_ylabel("Mean Cluttered Success Rate (%)", fontsize=10.5)
    ax.set_ylim(45, 108)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower left")
    plt.tight_layout()
    out2 = os.path.join(args.out_dir, "airsim_ntnu_retention_vs_latency.png")
    plt.savefig(out2)
    plt.close(fig)
    print("Wrote", out2)


if __name__ == "__main__":
    main()
