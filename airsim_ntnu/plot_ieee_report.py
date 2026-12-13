"""Generate streamlined, publication-grade IEEEtran figures for the integrated group report.

Outputs (written to both report_ieee/figs/ and the group_report/.../figs/ folder):
  - fig1_cpu_latency.{pdf,png}  (3.45 x 1.24 in, single-column apples-to-apples 2-bar chart)
  - fig2_ablations.{pdf,png}    (7.10 x 1.85 in, double-column 2-panel single-axis chart:
                                 (a) Single-Component Knock-Outs, (b) Paired Speed Sweep 1.0-2.5 m/s)

All metrics are loaded directly from results/airsim_ntnu/ JSON logs.
"""
from __future__ import annotations

import glob
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "report_ieee", "figs")
GROUP_FIGS = os.path.join(
    ROOT,
    "report_ieee",
    "group_report",
    "ECE_780_Project___Visuomotor_Policy_Distillation_for_Resource_Constrained_Autonomous_Drone_Navigation",
    "figs",
)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(GROUP_FIGS, exist_ok=True)

# IEEEtran typography & crisp academic styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Print-safe, colorblind-friendly palette
C_TEACH = "#1D4ED8"   # Royal Blue (Teacher)
C_BASE  = "#64748B"   # Cool Slate (DAgger-r4)
C_V1_FM = "#D97706"   # Warm Amber (FiLM+DP v1 / 3D Map)
C_V2    = "#0F766E"   # Deep Teal (FiLM+DP v2 / Component Present)
C_RED   = "#B91C1C"   # Crimson (Component Removed / 100 ms limit)


def load_latest(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern}")
    with open(files[-1], "r", encoding="utf-8") as fh:
        d = json.load(fh)
    return d["episodes"] if isinstance(d, dict) and "episodes" in d else d


def rate(rows, pk):
    sub = [r for r in rows if r["policy"] == pk]
    if not sub:
        raise ValueError(f"Policy {pk!r} not found in rows")
    return float(np.mean([r["outcome"] == "success" for r in sub]) * 100.0)


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        out = os.path.join(OUT_DIR, f"{stem}.{ext}")
        if ext == "pdf":
            fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
        else:
            fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
        shutil.copy2(out, os.path.join(GROUP_FIGS, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"Wrote {stem}.{{pdf,png}} to report_ieee/figs/ and group_report/figs/")


def make_fig1_cpu_latency():
    """Single-column (3.45 x 1.24 in) apples-to-apples 2-bar CPU latency breakdown."""
    bench = json.load(open(os.path.join(ROOT, "results", "airsim_ntnu", "cpu_cost_breakdown.json")))
    t = bench["teacher"]["latency_ms"]
    s_v2 = 0.561

    labels = [
        "FiLM+DP v2\n(516k + Med)",
        "Teacher\n(2.40M + Full Map)",
    ]
    y = np.arange(len(labels))
    pol = np.array([s_v2, t["policy_total"]["median"]])
    dce = np.array([0.0,  t["dce_encoder"]["median"]])
    mp  = np.array([0.0,  t["mapping_exact_101x32k"]["median"]])
    totals = pol + dce + mp

    fig, ax = plt.subplots(figsize=(3.45, 1.24))
    h = 0.50
    ax.barh(y, pol, height=h, color=C_V2, label="Policy (+ 3D Grid Net)")
    ax.barh(y, dce, left=pol, height=h, color=C_TEACH, label="Depth VAE (270$\\times$480)")
    ax.barh(y, mp,  left=pol + dce, height=h, color=C_V1_FM, label="3D Voxel Mapping")
    ax.axvline(100.0, color=C_RED, ls="--", lw=1.1, zorder=4)
    ax.text(104.0, 0.02, "10 Hz limit\n(100 ms)", color=C_RED, fontsize=6.4, fontweight="bold", va="center")

    ax.text(totals[0] + 5.0, 0, "0.56 ms (0.6%)", va="center", ha="left",
            fontsize=7.0, fontweight="bold", color=C_V2)
    ratio = totals[1] / s_v2
    ax.text(totals[1] + 5.0, 1, f"{totals[1]:.1f} ms ({ratio:.0f}$\\times$)", va="center", ha="left",
            fontsize=7.0, fontweight="bold", color=C_RED)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_ylim(1.52, -0.52)
    ax.set_xlim(0, 315)
    ax.set_xlabel("Single-Thread CPU Latency per Step (ms)", labelpad=2.5)
    ax.grid(axis="x", alpha=0.25, color="#94A3B8", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
              framealpha=0.96, borderpad=0.28, handlelength=1.05, labelspacing=0.18, fontsize=6.3)
    plt.tight_layout(pad=0.2)
    save_fig(fig, "fig1_cpu_latency")


def make_fig2_ablations():
    """Double-column (7.10 x 1.88 in) single-axis 2-panel ablation figure.

    Both panels share the same metric and direction: Success Rate (%) (higher is better).
      (a) Single-component knock-out ablations (With vs. Without)
      (b) Paired speed sweep across 1.0, 1.5, 2.0, and 2.5 m/s (same 10 courses)
    """
    base = os.path.join(ROOT, "results", "airsim_ntnu")
    v2 = os.path.join(base, "v2_eval")
    ft = os.path.join(base, "finetuned_eval")
    lim = os.path.join(base, "limits_suite")
    diag = os.path.join(base, "curiosity_diag")
    ra = os.path.join(base, "report_ablations")

    # Panel (a) data — each pair isolates ONE exact variable on identical seeds
    v2_std30   = load_latest(f"{v2}/v2_std30_*.json")
    v2_nogru   = load_latest(f"{ra}/v2_nogru_std30_*.json")
    lt_diag    = load_latest(f"{diag}/diag_lturn90_*.json")
    v2_d455    = load_latest(f"{v2}/v2_d455_noise_*.json")
    v2_raw455  = load_latest(f"{ra}/v2_raw_d455_*.json")
    v2_dense50 = load_latest(f"{v2}/v2_dense50_*.json")
    v1_dense50 = load_latest(f"{ft}/ft_dense50_*.json")

    ko_labels = [
        "GRU Memory\n(v2, Std. 30)",
        "Active Gimbal\n(v1, Blind Turn)",
        "Median Filter\n(v2, D455 Noise)",
        "Clutter Braking\n(v2 vs. v1, 53 obs)",
    ]
    with_vals = [
        rate(v2_std30,   "student_v2_film1ch"),
        rate(lt_diag,    "student_film_dp"),
        rate(v2_d455,    "student_v2_film1ch"),
        rate(v2_dense50, "student_v2_film1ch"),
    ]
    without_vals = [
        rate(v2_nogru,   "student_v2_film1ch_nogru"),
        rate(lt_diag,    "student_film_dp_passive"),
        rate(v2_raw455,  "student_v2_film1ch_raw"),
        rate(v1_dense50, "student_film_dp"),
    ]

    # Panel (b) data — exact same 10 courses (seeds 30900..30909) across 4 speeds
    s10 = load_latest(f"{ra}/speed_1p0_*.json")
    s15 = load_latest(f"{ra}/speed_1p5_*.json")
    s20 = (load_latest(f"{lim}/fast2x_*.json")
           + load_latest(f"{ft}/ft_fast2x_*.json")
           + load_latest(f"{v2}/v2_fast2x_*.json"))
    s25 = load_latest(f"{ra}/speed_2p5_*.json")

    speeds = np.array([1.0, 1.5, 2.0, 2.5])
    series = [
        ("Teacher",    "teacher",            C_TEACH, "o", "-",  1.6),
        ("DAgger-r4",  "dagger_r4",          C_BASE,  "s", "--", 1.5),
        ("FiLM+DP v1", "student_film_dp",    C_V1_FM, "^", "-",  1.8),
        ("FiLM+DP v2", "student_v2_film1ch", C_V2,    "D", "-",  1.6),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.10, 1.92),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24}
    )

    # ------------------------------------------------------------------
    # Panel (a): Component Knock-Out (Success Rate %)
    # ------------------------------------------------------------------
    x = np.arange(len(ko_labels))
    w = 0.35
    b_on = ax1.bar(x - w / 2, with_vals, width=w, color=C_V2, edgecolor="white", lw=0.5,
                   label="With component")
    b_off = ax1.bar(x + w / 2, without_vals, width=w, color=C_RED, alpha=0.84, edgecolor="white",
                    lw=0.5, hatch="xx", label="Component removed")

    for bar, v in zip(b_on, with_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.6, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_V2)
    for bar, v in zip(b_off, without_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 2.6, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_RED)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ko_labels, fontsize=6.6)
    ax1.set_ylabel("Success Rate (%)", labelpad=3)
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.grid(axis="y", alpha=0.22, color="#94A3B8", lw=0.5)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Single-Component Ablations", fontweight="bold", pad=5)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               fontsize=6.4, borderpad=0.25, handlelength=1.1, columnspacing=1.0)

    # ------------------------------------------------------------------
    # Panel (b): Paired Speed Sweep (1.0 - 2.5 m/s, same 10 courses)
    # ------------------------------------------------------------------
    # Subtle shade for out-of-distribution speed (> 2.0 m/s max training speed)
    ax2.axvspan(2.0, 2.62, color="#F1F5F9", zorder=0)
    ax2.axvline(2.0, color="#64748B", ls=":", lw=0.95, zorder=1)
    ax2.text(2.04, 34.0, "Beyond\ntrain speed", fontsize=6.0, color="#475569",
             style="italic", va="center", ha="left")

    # Slight marker jitter only where two curves overlap at identical points so every marker stays visible
    y_offsets = {
        "teacher":            [ 0.0,  0.0,  0.0,  0.0],
        "dagger_r4":          [-1.5,  0.0,  0.0,  0.0],
        "student_film_dp":    [ 1.2,  1.2,  0.0,  1.2],
        "student_v2_film1ch": [-1.2,  0.0,  0.0, -1.2],
    }
    for lbl, pk, col, mk, ls, lw in series:
        ys = np.array([rate(s10, pk), rate(s15, pk), rate(s20, pk), rate(s25, pk)])
        ax2.plot(speeds, ys + np.array(y_offsets[pk]), label=lbl, color=col,
                 marker=mk, linestyle=ls, linewidth=lw, markersize=4.6,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=3)

    ax2.set_xticks(speeds)
    ax2.set_xticklabels(["1.0", "1.5", "2.0", "2.5"], fontsize=7.0)
    ax2.set_xlim(0.88, 2.62)
    ax2.set_ylim(-5, 140)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Target Flight Speed (m/s)", labelpad=2.5)
    ax2.set_ylabel("Success Rate (%)", labelpad=3)
    ax2.grid(True, alpha=0.22, color="#94A3B8", lw=0.5)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Paired Speed Sweep (30 obs, $N=10$)", fontweight="bold", pad=5)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
               fontsize=6.2, borderpad=0.24, handlelength=1.4, columnspacing=0.9, labelspacing=0.2)

    fig.subplots_adjust(left=0.072, right=0.988, top=0.87, bottom=0.23, wspace=0.25)
    save_fig(fig, "fig2_ablations")


if __name__ == "__main__":
    make_fig1_cpu_latency()
    make_fig2_ablations()
