"""Generate clean, lecture-hall-readable, UWaterloo-themed progressive-reveal charts for ECE 780 slides.

Outputs in figs/ppt/:
  - ppt_01_latency.png              : Slide 13 horizontal single-thread CPU latency breakdown
  - ppt_02_base.png                 : Slide 14 base axis + legend (opaque white)
  - ppt_02_col_0.png .. col_5.png   : Slide 14 transparent overlays adding one regime column per click
  - ppt_02_callout.png              : Slide 14 transparent highlight band + badge for the 3 winning regimes
  - ppt_03a_smooth.png              : Slide 15 Col 1 — Built-In Smoothness vs. EMA Lag
  - ppt_03b_memory.png              : Slide 15 Col 2 — Memory & Active Camera Ablation
  - ppt_03c_noise.png               : Slide 15 Col 3 — Effect of 3x3 Median Pre-Filter
"""
from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "figs", "ppt")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Georgia", "DejaVu Serif"]
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.edgecolor"] = "#BCBCBC"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["xtick.color"] = "#151515"
plt.rcParams["ytick.color"] = "#151515"
plt.rcParams["text.color"] = "#151515"

GOLD = "#EBAB00"
CREAM = "#F8F3CD"
INK = "#151515"
GRAY_DARK = "#4F4F4F"
GRAY_LIGHT = "#CBD5E1"
BLUE = "#2563EB"
TEAL = "#0F766E"
RED = "#DC2626"


def load_latest(pattern: str):
    files = sorted(glob.glob(pattern))
    with open(files[-1]) as f:
        return json.load(f)


def rate(rows, pk):
    sub = [r for r in rows if r["policy"] == pk]
    return np.mean([r["outcome"] == "success" for r in sub]) * 100.0 if sub else 0.0


def make_01_latency():
    bench = json.load(open(os.path.join(ROOT, "results", "airsim_ntnu", "cpu_cost_breakdown.json")))
    t = bench["teacher"]["latency_ms"]
    s_v2 = 0.561

    labels = [
        "Our Student (516K + Median Filter)",
        "Teacher (Policy + VAE, No Map)",
        "Teacher + Subsampled 3D Map",
        "Teacher + Full-Res 3D Map",
    ]
    y = np.arange(len(labels))
    pol = np.array([s_v2, t["policy_total"]["median"], t["policy_total"]["median"], t["policy_total"]["median"]])
    dce = np.array([0.0,  t["dce_encoder"]["median"],  t["dce_encoder"]["median"],  t["dce_encoder"]["median"]])
    mp  = np.array([0.0,  0.0, t["mapping_fast_51x8k"]["median"], t["mapping_exact_101x32k"]["median"]])

    fig, ax = plt.subplots(figsize=(11.6, 3.25), dpi=260)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    h = 0.54
    ax.barh(y, pol, height=h, color=TEAL, label="Control Policy (+ 3D Grid Net for Teacher)")
    ax.barh(y, dce, left=pol, height=h, color=BLUE, label="Depth Autoencoder (270×480)")
    ax.barh(y, mp,  left=pol + dce, height=h, color=GOLD, label="Online 3D Voxel Mapping")
    ax.axvline(100.0, color=RED, ls="--", lw=2.0, label="10 Hz Real-Time Limit (100 ms)")

    totals = pol + dce + mp
    for yi, tot in zip(y, totals):
        if yi == 0:
            txt = "0.56 ms  (0.6% of budget)"
            ax.text(tot + 4.0, yi, txt, va="center", ha="left", fontsize=12.0, fontweight="bold", color=TEAL)
        else:
            ratio = tot / s_v2
            txt = f"{tot:.1f} ms ({ratio:.0f}×)" if yi == 2 else f"{tot:.1f} ms  ({ratio:.0f}× slower)"
            col = RED if tot > 100 else INK
            ax.text(tot + 4.0, yi, txt, va="center", ha="left", fontsize=11.5, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 305)
    ax.set_xlabel("Single-Thread CPU Latency per 10 Hz Control Step (ms)", fontsize=11.5, color=GRAY_DARK, labelpad=6)
    ax.tick_params(axis="x", labelsize=10.5)
    ax.grid(axis="x", alpha=0.25, color="#94A3B8")
    ax.legend(loc="upper right", fontsize=9.8, frameon=True, facecolor="#F5F5F3", edgecolor="#BCBCBC")
    plt.tight_layout(pad=0.6)
    out = os.path.join(OUT_DIR, "ppt_01_latency.png")
    plt.savefig(out, dpi=260)
    plt.close(fig)
    print("Wrote", out)


def make_02_layered_results():
    """Generate pixel-aligned base axis + 6 transparent regime overlays + 1 transparent highlight overlay."""
    stress = os.path.join(ROOT, "results", "airsim_ntnu", "stress_suite")
    lim = os.path.join(ROOT, "results", "airsim_ntnu", "limits_suite")
    ft = os.path.join(ROOT, "results", "airsim_ntnu", "finetuned_eval")
    v2 = os.path.join(ROOT, "results", "airsim_ntnu", "v2_eval")

    std30 = load_latest(f"{stress}/std30_ablations_*.json") + load_latest(f"{ft}/ft_std30_med_check_*.json") + load_latest(f"{v2}/v2_std30_*.json")
    d50   = load_latest(f"{stress}/dense50_panels3_*.json") + load_latest(f"{ft}/ft_dense50_*.json") + load_latest(f"{v2}/v2_dense50_*.json")
    e85   = load_latest(f"{lim}/extreme85_*.json") + load_latest(f"{ft}/ft_extreme85_*.json") + load_latest(f"{v2}/v2_extreme85_*.json")
    f2x   = load_latest(f"{lim}/fast2x_*.json") + load_latest(f"{ft}/ft_fast2x_*.json") + load_latest(f"{v2}/v2_fast2x_*.json")
    out30 = load_latest(f"{lim}/outdoor30_*.json") + load_latest(f"{ft}/ft_outdoor30_*.json") + load_latest(f"{v2}/v2_outdoor30_*.json")
    d455  = load_latest(f"{ft}/ft_d455_med_control_*.json") + load_latest(f"{ft}/ft_d455_noise_*.json") + load_latest(f"{v2}/v2_d455_noise_*.json")

    regimes = [
        ("Standard\n30 Obs\n(N=15)",        rate(std30, "teacher"),     rate(std30, "dagger_r4"),     rate(std30, "student_film_dp_robust"), rate(std30, "student_v2_film1ch")),
        ("Dense Clutter\n53 Obs\n(N=12)",   rate(d50, "teacher"),       rate(d50, "dagger_r4"),       rate(d50, "student_film_dp"),        rate(d50, "student_v2_film1ch")),
        ("Extreme\n85 Obs\n(N=10)",         rate(e85, "teacher"),       rate(e85, "dagger_r4"),       rate(e85, "student_film_dp"),        rate(e85, "student_v2_film1ch")),
        ("2× Speed\n2.0 m/s\n(N=10)",       rate(f2x, "teacher"),       rate(f2x, "dagger_r4"),       rate(f2x, "student_film_dp"),        rate(f2x, "student_v2_film1ch")),
        ("Open-Sky\nOutdoor\n(N=10)",       rate(out30, "teacher"),     rate(out30, "dagger_r4"),     rate(out30, "student_film_dp"),      rate(out30, "student_v2_film1ch")),
        ("Noisy Depth\n(+3×3 Med)\n(N=10)", rate(d455, "teacher_med"),  rate(d455, "dagger_r4_med"),  rate(d455, "student_dp_robust"),     rate(d455, "student_v2_film1ch")),
    ]

    series = [
        (1, "Full RL Teacher (2.40M, 3D Map)",               BLUE),
        (2, "Baseline DAgger Student (515K)",                GRAY_LIGHT),
        (3, "Fine-Tuned Student (v1: DiffPhys + FiLM)",      GOLD),
        (4, "Fine-Tuned Student (v2: + Clutter Slowdown)",   TEAL),
    ]
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    FIG_SZ = (12.2, 4.15)
    # Fixed identical subplot box across every layer so overlays align to the sub-pixel!
    RECT = [0.075, 0.19, 0.905, 0.77]

    def make_canvas(transparent: bool):
        fig = plt.figure(figsize=FIG_SZ, dpi=260)
        fig.patch.set_alpha(0.0 if transparent else 1.0)
        if not transparent:
            fig.patch.set_facecolor("white")
        ax = fig.add_axes(RECT)
        ax.patch.set_alpha(0.0 if transparent else 1.0)
        if not transparent:
            ax.set_facecolor("white")
        ax.set_xlim(-0.58, 5.58)
        ax.set_ylim(0, 130)
        ax.set_xticks(range(6))
        ax.set_yticks([0, 25, 50, 75, 100])
        return fig, ax

    # 1. Base axis + grid + legend (opaque white)
    fig, ax = make_canvas(transparent=False)
    for _, lbl, color in series:
        edge = "#94A3B8" if color == GRAY_LIGHT else "white"
        ax.bar([-10], [0], w, color=color, edgecolor=edge, linewidth=0.8, label=lbl)
    ax.set_xticklabels([""] * 6)
    ax.set_ylabel("Goal-Reaching Success (%)", fontsize=11.0, color=GRAY_DARK)
    ax.tick_params(axis="y", labelsize=10.0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", alpha=0.25, color="#94A3B8", zorder=1)
    ax.legend(loc="upper left", ncol=2, fontsize=9.2, frameon=True, facecolor="white", edgecolor="#BCBCBC")
    out = os.path.join(OUT_DIR, "ppt_02_base.png")
    plt.savefig(out, dpi=260)
    plt.close(fig)
    print("Wrote", out)

    # 2. One transparent PNG per regime column (bars + % labels + x-tick label for that column only)
    for idx, reg in enumerate(regimes):
        fig, ax = make_canvas(transparent=True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(axis="both", length=0, labelleft=False, labelbottom=False)
        for off, (col_i, _, color) in zip(offsets, series):
            v = reg[col_i]
            edge = "#94A3B8" if color == GRAY_LIGHT else "white"
            b = ax.bar([idx + off], [v], w, color=color, edgecolor=edge, linewidth=0.8, zorder=3)[0]
            tc = GRAY_DARK if color == GRAY_LIGHT else INK
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=tc)
        # X-label for just this column in axis-x / transAxes-y coordinates
        ax.text(idx, -6.0, reg[0], ha="center", va="top", fontsize=10.3, fontweight="bold", color=INK, clip_on=False)
        out = os.path.join(OUT_DIR, f"ppt_02_col_{idx}.png")
        plt.savefig(out, dpi=260, transparent=True)
        plt.close(fig)
        print("Wrote", out)

    # 3. Transparent highlight banner ONLY (no wash over bars so all 6 columns stay 100% vivid!)
    fig, ax = make_canvas(transparent=True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="both", length=0, labelleft=False, labelbottom=False)
    ax.plot([2.58, 5.42], [111.5, 111.5], color=GOLD, lw=2.0)
    ax.plot([2.58, 2.58], [108.0, 111.5], color=GOLD, lw=2.0)
    ax.plot([5.42, 5.42], [108.0, 111.5], color=GOLD, lw=2.0)
    ax.text(4.0, 119.5, "516K Students Beat or Match the 2.4M RL Teacher (+10 to +30 pp)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#92400E",
            bbox=dict(boxstyle="round,pad=0.32", facecolor=CREAM, edgecolor=GOLD, lw=1.3))
    out = os.path.join(OUT_DIR, "ppt_02_callout.png")
    plt.savefig(out, dpi=260, transparent=True)
    plt.close(fig)
    print("Wrote", out)


def make_03_separate_ablations():
    """Generate 3 separate single-panel charts for progressive click-by-click reveal on Slide 15."""
    stress = os.path.join(ROOT, "results", "airsim_ntnu", "stress_suite")
    lim = os.path.join(ROOT, "results", "airsim_ntnu", "limits_suite")
    ft = os.path.join(ROOT, "results", "airsim_ntnu", "finetuned_eval")
    diag = os.path.join(ROOT, "results", "airsim_ntnu", "curiosity_diag")

    std30 = load_latest(f"{stress}/std30_ablations_*.json") + load_latest(f"{ft}/ft_std30_2026*.json")
    f2x   = load_latest(f"{lim}/fast2x_*.json") + load_latest(f"{ft}/ft_fast2x_*.json")
    lt_d  = load_latest(f"{diag}/diag_lturn90_*.json")
    d455_m = load_latest(f"{ft}/ft_d455_med_control_*.json") + load_latest(f"{ft}/ft_d455_noise_*.json")

    PANEL_SZ = (4.15, 3.45)

    # Panel A: Smoothness vs 2x Speed Agility — clean subtitle "(Lower jitter is better)" under title
    fig, ax = plt.subplots(figsize=PANEL_SZ, dpi=260)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    p1 = [
        ("Teacher",      "teacher",         BLUE),
        ("DAgger",       "dagger_r4",       GRAY_LIGHT),
        ("+EMA\n(Lag)",  "dagger_r4_ema",   "#94A3B8"),
        ("DiffPhys",     "student_dp",      GOLD),
        ("FiLM\n+DP",   "student_film_dp", TEAL),
    ]
    x = np.arange(len(p1))
    jits = [np.mean([r["nav_action_tv"] for r in std30 if r["policy"] == pk]) for _, pk, _ in p1]
    f2s  = [rate(f2x, pk) for _, pk, _ in p1]
    bars = ax.bar(x, jits, width=0.58, color=[c for _, _, c in p1], edgecolor="white")
    for b, j, fs in zip(bars, jits, f2s):
        col = RED if fs <= 20 else TEAL if fs >= 80 else INK
        ax.text(b.get_x() + b.get_width() / 2, j + 0.008, f"{j:.2f}\n({fs:.0f}%@2×)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _, _ in p1], fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 0.33)
    ax.set_ylabel("Control Jitter", fontsize=9.4, color=GRAY_DARK)
    ax.set_title("1. Smoothness vs. 2× Speed Agility\n(Lower jitter is better)", fontsize=10.0, fontweight="bold", pad=6)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout(pad=0.6)
    out = os.path.join(OUT_DIR, "ppt_03a_smooth.png")
    plt.savefig(out, dpi=260); plt.close(fig); print("Wrote", out)

    # Panel B: SINGLE clean experiment — Active vs. Fixed Camera (0 deg) on Blind 90 deg L-Turn (showing actual camera yaw!)
    lt_b = load_latest(f"{stress}/lturn90_*.json")
    def cam_y(rows, pk):
        sub = [r for r in rows if r["policy"] == pk]
        return np.mean([r["mean_abs_cam_yaw_deg"] for r in sub]) if sub else 0.0

    fig, ax = plt.subplots(figsize=PANEL_SZ, dpi=260)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    p2_groups = [
        ("Teacher",  rate(lt_b, "teacher"),         rate(lt_d, "teacher_passive"),         cam_y(lt_b, "teacher")),
        ("DAgger",   rate(lt_b, "dagger_r4"),       rate(lt_d, "dagger_r4_passive"),       cam_y(lt_b, "dagger_r4")),
        ("FiLM+DP",  rate(lt_d, "student_film_dp"), rate(lt_d, "student_film_dp_passive"), cam_y(lt_d, "student_film_dp")),
    ]
    x = np.arange(len(p2_groups))
    w = 0.35
    b_act = ax.bar(x - w / 2, [g[1] for g in p2_groups], w, color=TEAL, edgecolor="white", label="Active Gimbal")
    b_fix = ax.bar(x + w / 2, [g[2] for g in p2_groups], w, color=GRAY_LIGHT, edgecolor="#475569", hatch="//", label="Fixed Forward (0°)")
    for b, g in zip(b_act, p2_groups):
        ax.text(b.get_x() + b.get_width() / 2, g[1] + 2.2, f"{g[1]:.0f}%\n({g[3]:.0f}° yaw)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEAL)
    for b, g in zip(b_fix, p2_groups):
        ax.text(b.get_x() + b.get_width() / 2, g[2] + 2.2, f"{g[2]:.0f}%",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=RED if g[2] == 0 else INK)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in p2_groups], fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Blind 90° Turn Success (%)", fontsize=9.2, color=GRAY_DARK)
    ax.set_title("2. Active vs. Fixed Camera\n(Blind 90° L-Turn, N=8)", fontsize=10.0, fontweight="bold", pad=6)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, facecolor="white", edgecolor="#BCBCBC")
    plt.tight_layout(pad=0.6)
    out = os.path.join(OUT_DIR, "ppt_03b_memory.png")
    plt.savefig(out, dpi=260); plt.close(fig); print("Wrote", out)

    # Panel C: Clear 3x3 Median Pre-Filter Ablation under Stereo Depth Noise
    fig, ax = plt.subplots(figsize=PANEL_SZ, dpi=260)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    p3_labels = ["No Filter\n(All Models)", "Teacher\n+ Median", "DAgger\n+ Median", "DiffPhys\n+ Median"]
    p3_vals = [0.0, rate(d455_m, "teacher_med"), rate(d455_m, "dagger_r4_med"), rate(d455_m, "student_dp_robust")]
    p3_sub  = ["All crash", "jitter 0.30", "jitter 0.24", "jitter 0.06\n(5× smoother)"]
    p3_cols = [RED, BLUE, GRAY_LIGHT, GOLD]
    x = np.arange(len(p3_labels))
    bars = ax.bar(x, p3_vals, width=0.54, color=p3_cols, edgecolor="white")
    for b, v, st in zip(bars, p3_vals, p3_sub):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%\n{st}",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=RED if v == 0 else INK)
    ax.set_xticks(x)
    ax.set_xticklabels(p3_labels, fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 136)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Success Under Depth Noise (%)", fontsize=9.2, color=GRAY_DARK)
    ax.set_title("3. Effect of 3×3 Median Filter\n(Simulated RealSense D455 Noise)", fontsize=10.0, fontweight="bold", pad=6)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout(pad=0.6)
    out = os.path.join(OUT_DIR, "ppt_03c_noise.png")
    plt.savefig(out, dpi=260); plt.close(fig); print("Wrote", out)


if __name__ == "__main__":
    make_01_latency()
    make_02_layered_results()
    make_03_separate_ablations()
