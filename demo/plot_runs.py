"""Top-down plots of AirSim demo runs (demo/out/course_*.json or compare_*.json).

    demo\\.venv\\Scripts\\python.exe demo\\plot_runs.py demo\\out\\course_s1_v6_d1.json [...] --out figs\\airsim_topdown.png
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

COL = {"A0": "tab:blue", "A1": "tab:green", "B": "tab:orange"}
NAME = {"A0": "A s0 (decay)", "A1": "A s1 (decay)", "B": "B (BPTT)"}
GROUND_Z = 1.0


def draw(ax, course):
    alt_z = course["start"][2]
    for o in course["obstacles"]:
        zlo, zhi = o["z"] - o["sz"] / 2, o["z"] + o["sz"] / 2
        if not (zlo - 0.3 <= alt_z <= zhi + 0.3):   # only what's near flight height
            fc = "0.85"
        else:
            fc = "0.35" if o["kind"] == "pole" else "0.55"
        if o["kind"] in ("pole", "ball"):
            ax.add_patch(Circle((o["x"], -o["y"]), o["sx"] / 2, color=fc, lw=0))
        else:
            ax.add_patch(Rectangle((o["x"] - o["sx"] / 2, -o["y"] - o["sy"] / 2), o["sx"], o["sy"], color=fc, lw=0))
    s, g = course["start"], course["goal"]
    ax.plot(s[0], -s[1], "go", ms=9)
    ax.plot(g[0], -g[1], "r*", ms=16)
    for r in course["runs"]:
        t = r["traj"]
        xs, ys = [p[1] for p in t], [-p[2] for p in t]
        ax.plot(xs, ys, "-", color=COL[r["policy"]], lw=2.2,
                label=f"{NAME[r['policy']]}: {r['outcome']} {r['time_s']:.1f}s, avg {r['avg_speed']:.1f} m/s")
        if r["outcome"] == "crash":
            ax.plot(xs[-1], ys[-1], "x", color="red", ms=13, mew=3)
    ax.set_aspect("equal")
    ax.set_xlim(s[0] - 3, s[0] + course["length"] + 3)
    ax.set_ylim(-15, 15)
    ax.set_title(f"AirSim Blocks, course seed {course['seed']}: target {course['speed']:g} m/s, "
                 f"density x{course['density']:g}, {len(course['obstacles'])} obstacles", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m, left +)")
    ax.grid(alpha=0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="figs/airsim_topdown.png")
    a = ap.parse_args()
    n = len(a.files)
    fig, axes = plt.subplots(n, 1, figsize=(13, 4.2 * n), squeeze=False)
    for ax, fn in zip(axes[:, 0], a.files):
        draw(ax, json.load(open(fn)))
    fig.suptitle("Trained DiffPhysDrone policies flown in AirSim (unseen simulator). Top-down; dark = poles, "
                 "grey = obstacles at flight height, light = above/below", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
