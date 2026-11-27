#!/usr/bin/env python
"""Held-out evaluation of trained DiffPhysDrone policies in the DiffPhysDrone training simulator.

Runs every policy on *identical* random worlds (same seed -> same obstacles, start/goal, wind and
dynamics noise), with gradients off, and reports:
  - collision-free rate (the code's "success": nearest obstacle never closer than the margin),
  - average speed and speed-tracking error, final distance to goal, progress toward goal,
broken down by the world's commanded max speed (3-13 m/s with --speed_mtp 4).
Also writes a top-down trajectory figure (A vs B in the same worlds) and a depth-input strip.

Run in WSL, env `diffphys`:
    python /mnt/c/Users/tejas/dev/Waterloo/ECE780/scripts/eval_diffphys.py
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

DP = os.path.expanduser("~/ece780/DiffPhysDrone")
sys.path.insert(0, DP)
from env_cuda import Env  # noqa: E402
from model import Model  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
POLICIES = {
    "A_seed0": "checkpoints/diffphys_A_seed0_it50k.pth",
    "A_seed1": "checkpoints/diffphys_A_seed1_it50k.pth",
    "B_bptt_seed0": "checkpoints/diffphys_B_bptt_seed0_it20k.pth",
}


def make_env(B, device):
    # identical to configs/single_agent.args
    return Env(B, 64, 48, 0.4, device, fov_x_half_tan=0.82, single=True, gate=False, ground_voxels=True,
               scaffold=False, speed_mtp=4, random_rotation=True, cam_angle=20)


@torch.no_grad()
def rollout(model, env, seed, T=150, keep_depth_of=None, yaw_drift=False):
    """Mirror of the training loop in main_cuda.py (act_lag 1), without gradients.

    yaw_drift=True reproduces training exactly: the commanded direction is the *initial* vector to the goal,
    rotated by a random ~5 deg/s drift every step (simulated odometry drift), so the goal marker is not where
    the drone is told to go. Default False recomputes target = p_target - p each step (like deployment)."""
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    env.reset()
    B = env.batch_size
    dev = env.p.device
    h = None
    act_buffer = [env.act] * 2
    target_v_raw = env.p_target - env.p
    drift_av = torch.randn(B, device=dev) * (5 * math.pi / 180 / 15)
    z, o = torch.zeros_like(drift_av), torch.ones_like(drift_av)
    R_drift = torch.stack([torch.cos(drift_av), -torch.sin(drift_av), z, torch.sin(drift_av), torch.cos(drift_av), z,
                           z, z, o], -1).reshape(B, 3, 3)
    P, V, TV, D = [], [], [], []
    depth_frames = []
    for t in range(T):
        ctl_dt = random.normalvariate(1 / 15, 0.1 / 15)
        depth, _ = env.render(ctl_dt)
        P.append(env.p.clone())
        D.append(torch.norm(env.find_vec_to_nearest_pt(), 2, -1))
        if yaw_drift:
            target_v_raw = torch.squeeze(target_v_raw[:, None] @ R_drift, 1)
        else:
            target_v_raw = env.p_target - env.p
        env.run(act_buffer[t], ctl_dt, target_v_raw)
        fwd = env.R[:, :, 0].clone()
        up = torch.zeros_like(fwd)
        fwd[:, 2] = 0
        up[:, 2] = 1
        fwd = F.normalize(fwd, 2, -1)
        R = torch.stack([fwd, torch.cross(up, fwd, dim=-1), up], -1)
        tvn = torch.norm(target_v_raw, 2, -1, keepdim=True)
        target_v = target_v_raw / tvn * torch.minimum(tvn, env.max_speed)
        local_v = torch.squeeze(env.v[:, None] @ R, 1)
        state = torch.cat([local_v, torch.squeeze(target_v[:, None] @ R, 1), env.R[:, 2], env.margin[:, None]], -1)
        x = 3 / depth.clamp(0.3, 24) - 0.6 + torch.randn_like(depth) * 0.02
        x = F.max_pool2d(x[:, None], 4, 4)
        if keep_depth_of is not None:
            depth_frames.append((depth[keep_depth_of].cpu().numpy(), x[keep_depth_of, 0].cpu().numpy()))
        act, _, h = model(x, state, h)
        a_pred, v_pred, *_ = (R @ act.reshape(B, 3, -1)).unbind(-1)
        act = (a_pred - v_pred - env.g_std) * env.thr_est_error[:, None] + env.g_std
        act_buffer.append(act)
        V.append(env.v.clone())
        TV.append(target_v)
    P, V, TV, D = map(torch.stack, (P, V, TV, D))  # (T,B,...) ; D: (T,10,B) sub-step distances
    clearance = (D - env.margin).amin(1)  # (T,B), same criterion as main_cuda.py's `success`
    success = (clearance > 0).all(0)
    speed = V.norm(dim=-1)
    tv_unit = F.normalize(TV, dim=-1)
    fwd_v = (V * tv_unit).sum(-1)
    d0 = (env.p_target - P[0]).norm(dim=-1)
    dT = (env.p_target - P[-1]).norm(dim=-1)
    out = {
        "success": success.float().cpu(),
        "avg_speed": speed.mean(0).cpu(),
        "max_speed_cmd": env.max_speed[:, 0].cpu(),
        "speed_err": (fwd_v - TV.norm(dim=-1)).abs().mean(0).cpu(),
        "final_dist": dT.cpu(),
        "progress": ((d0 - dT) / d0).cpu(),
        "min_clearance": clearance.amin(0).cpu(),
        "first_collision_t": torch.where(success, torch.full_like(success, -1, dtype=torch.long),
                                         (clearance <= 0).float().argmax(0)).cpu(),
    }
    world = {"balls": env.balls.cpu(), "cyl": env.cyl.cpu(), "voxels": env.voxels.cpu(),
             "p": P.cpu(), "p_target": env.p_target.cpu(), "margin": env.margin.cpu()}
    return out, world, depth_frames


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=8, help="x 256 episodes")
    ap.add_argument("--seed0", type=int, default=10_000, help="eval seeds are disjoint from training (0/1)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "diffphys_eval"))
    ap.add_argument("--yaw_drift", action="store_true", help="training-time commanded-direction drift (see rollout)")
    args = ap.parse_args()
    tag = "_yawdrift" if args.yaw_drift else ""
    args.out += tag
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    B = 256
    env = make_env(B, dev)
    res, worlds = {}, {}
    for name, ck in POLICIES.items():
        model = Model(10, 6).to(dev).eval()
        model.load_state_dict(torch.load(os.path.join(ROOT, ck), map_location=dev))
        chunks = []
        for b in range(args.batches):
            out, world, frames = rollout(model, env, args.seed0 + b, keep_depth_of=0 if b == 0 else None,
                                         yaw_drift=args.yaw_drift)
            chunks.append(out)
            if b == 0:
                worlds[name] = (world, frames)
        res[name] = {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
        print(name, "done")

    # ---- table
    bins = [(3, 5), (5, 8), (8, 13.01)]
    summary = {}
    lines = ["| policy | episodes | collision-free (95% CI) | avg speed m/s | speed-tracking err m/s | progress to goal | "
             + " | ".join(f"collision-free @ v_max {lo:g}-{hi:.0f}" for lo, hi in bins) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(bins)]
    for name, r in res.items():
        n = len(r["success"])
        k = int(r["success"].sum())
        p, lo, hi = wilson(k, n)
        per_bin = []
        for blo, bhi in bins:
            m = (r["max_speed_cmd"] >= blo) & (r["max_speed_cmd"] < bhi)
            kb, nb = int(r["success"][m].sum()), int(m.sum())
            per_bin.append((kb / max(nb, 1), nb))
        summary[name] = {"n": n, "success": p, "ci": [lo, hi], "avg_speed": float(r["avg_speed"].mean()),
                         "speed_err": float(r["speed_err"].mean()), "progress": float(r["progress"].mean()),
                         "per_bin": {f"{blo}-{bhi:.0f}": {"success": s, "n": nb} for (blo, bhi), (s, nb) in zip(bins, per_bin)}}
        lines.append(f"| {name} | {n} | {p:.3f} ({lo:.3f}-{hi:.3f}) | {summary[name]['avg_speed']:.2f} | "
                     f"{summary[name]['speed_err']:.2f} | {summary[name]['progress']:.2f} | "
                     + " | ".join(f"{s:.3f} (n={nb})" for s, nb in per_bin) + " |")
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(table + "\n")

    # ---- figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    wA, framesA = worlds["A_seed0"]
    wB, _ = worlds["B_bptt_seed0"]
    sA, sB = res["A_seed0"], res["B_bptt_seed0"]
    # pick 6 worlds spanning speeds, from the first batch (identical worlds for A and B)
    order = torch.argsort(wA["p_target"].new_tensor(sA["max_speed_cmd"][:B]))
    picks = [int(order[int(q * (B - 1))]) for q in (0.1, 0.3, 0.5, 0.7, 0.85, 0.97)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, b in zip(axes.flat, picks):
        pA, pB = wA["p"][:, b], wB["p"][:, b]
        # obstacles that intersect the flight altitude band (|z - z_drone| < r): draw as footprints
        zf = float(pA[:, 2].mean())
        for bx, by, bz, br in wA["balls"][b].tolist():
            if abs(bz - zf) < br:
                rr = math.sqrt(max(br * br - (bz - zf) ** 2, 0))
                ax.add_patch(Circle((bx, by), rr, color="0.55", alpha=0.7, lw=0))
        for cx, cy, cr in wA["cyl"][b].tolist():
            ax.add_patch(Circle((cx, cy), cr, color="0.25", alpha=0.8, lw=0))
        for vx, vy, vz, hx, hy, hz in wA["voxels"][b].tolist():
            if abs(vz - zf) < hz:
                ax.add_patch(Rectangle((vx - hx, vy - hy), 2 * hx, 2 * hy, color="0.55", alpha=0.7, lw=0))
        ax.plot(pA[:, 0], pA[:, 1], "-", color="tab:blue", lw=2,
                label=f"A (decay): {'ok' if sA['success'][b] else 'COLLIDED'}, {sA['avg_speed'][b]:.1f} m/s")
        ax.plot(pB[:, 0], pB[:, 1], "-", color="tab:orange", lw=2,
                label=f"B (BPTT): {'ok' if sB['success'][b] else 'COLLIDED'}, {sB['avg_speed'][b]:.1f} m/s")
        for p_, s_, c_ in ((pA, sA, "tab:blue"), (pB, sB, "tab:orange")):
            t = int(s_["first_collision_t"][b])
            if t >= 0:
                ax.plot(p_[t, 0], p_[t, 1], "x", color="red", ms=12, mew=3)
        ax.plot(pA[0, 0], pA[0, 1], "go", ms=8)
        ax.plot(pA[-1, 0], pA[-1, 1], "s", color="tab:blue", ms=7)
        ax.plot(pB[-1, 0], pB[-1, 1], "s", color="tab:orange", ms=7)
        tg = wA["p_target"][b]
        ax.plot(tg[0], tg[1], "r*", ms=16)
        allp = torch.cat([pA, pB, tg[None]])
        lo, hi = allp[:, :2].amin(0) - 4, allp[:, :2].amax(0) + 4
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect("equal")
        ax.set_title(f"world {b}: v_max = {sA['max_speed_cmd'][b]:.1f} m/s")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.2)
    fig.suptitle("DiffPhysDrone training simulator, held-out worlds (seed ≥ 10000): top-down view at flight altitude.\n"
                 "Same world, start (●), goal (★) and noise for both policies; ■ = position at 10 s. Dark discs = poles, grey = spheres/boxes cut at flight height.")
    fig.tight_layout()
    fn = os.path.join(ROOT, "figs", f"diffphys_eval_topdown{tag}.png")
    fig.savefig(fn, dpi=110)
    print("wrote", fn)

    # depth strip: what the policy sees (A, world 0)
    ts = [0, 15, 30, 45, 60, 75]
    fig, axes = plt.subplots(2, len(ts), figsize=(2.6 * len(ts), 4.4))
    for j, t in enumerate(ts):
        d, x = framesA[t]
        axes[0, j].imshow(d, cmap="viridis_r", vmin=0, vmax=12)
        axes[0, j].set_title(f"t = {t / 15:.1f} s", fontsize=9)
        axes[1, j].imshow(x, cmap="magma", vmin=-0.6, vmax=3 / 0.3 - 0.6)
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axes[0, 0].set_ylabel("rendered depth\n64×48 (m)")
    axes[1, 0].set_ylabel("network input\n16×12 (3/d − 0.6,\nmax-pooled)")
    fig.suptitle("DiffPhysDrone simulator: depth the policy sees (policy A, world 0)")
    fig.tight_layout()
    fn = os.path.join(ROOT, "figs", f"diffphys_depth_strip{tag}.png")
    fig.savefig(fn, dpi=110)
    print("wrote", fn)

    # success / speed vs commanded max speed
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    edges = np.arange(3, 13.5, 1.25)
    for name, c in (("A_seed0", "tab:blue"), ("A_seed1", "tab:green"), ("B_bptt_seed0", "tab:orange")):
        r = res[name]
        ms = r["max_speed_cmd"].numpy()
        idx = np.digitize(ms, edges) - 1
        xs = (edges[:-1] + edges[1:]) / 2
        succ = [r["success"].numpy()[idx == i].mean() for i in range(len(xs))]
        spd = [r["avg_speed"].numpy()[idx == i].mean() for i in range(len(xs))]
        a1.plot(xs, succ, "o-", color=c, label=name)
        a2.plot(xs, spd, "o-", color=c, label=name)
    a2.plot([3, 13], [3, 13], "k:", lw=1, label="avg = commanded max")
    a1.set_xlabel("commanded max speed (m/s)"); a1.set_ylabel("collision-free rate"); a1.set_ylim(0.5, 1.0)
    a2.set_xlabel("commanded max speed (m/s)"); a2.set_ylabel("average speed over 10 s rollout (m/s)")
    for a in (a1, a2):
        a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.suptitle(f"Held-out eval in the DiffPhysDrone simulator ({args.batches * B} worlds per policy)")
    fig.tight_layout()
    fn = os.path.join(ROOT, "figs", f"diffphys_eval_vs_speed{tag}.png")
    fig.savefig(fn, dpi=110)
    print("wrote", fn)


if __name__ == "__main__":
    main()
