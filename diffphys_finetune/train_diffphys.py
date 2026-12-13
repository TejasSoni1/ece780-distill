"""End-to-end differentiable physics fine-tuning of Eduardo's 515k student (+ optional 576-param FiLM camera conditioning).

Warm-starts directly from checkpoints/eduardo/student_ceiling_dagger_r4.pt and trains through our vectorized
GPU differentiable active-perception surrogate (diffphys_finetune/surrogate_env.py) with:
  - DiffPhysDrone temporal gradient decay (0.4**dt)
  - Exact analytical smooth obstacle-clearance barrier (r_safe = 0.44 m) across dense static clutter (up to 65 obs),
    dynamic moving obstacles, realistic RealSense D455 depth noise/outliers, outdoor open-sky, and 1.0-2.0 m/s speeds
  - Explicit temporal action-smoothness loss (baking out student flight oscillation at the weight level)
  - Gentle distance-gated anchor to the frozen pretrained DAgger student (preserving active camera scanning)

Run in WSL conda env `diffphys` (RTX 5070 Ti, CUDA 12.8):
    python diffphys_finetune/train_diffphys.py --use_film --iters 600 --out checkpoints/finetuned/student_film_dp.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from diffphys_finetune.film_student import FiLMStudentNet, depth_to_3ch_student
from diffphys_finetune.surrogate_env import DiffPhysActiveEnv, euler_xyz_to_R_batch

DEFAULT_INIT_CKPT = os.path.join(ROOT, "checkpoints", "eduardo", "student_ceiling_dagger_r4.pt")


def rollout_and_loss(
    env: DiffPhysActiveEnv,
    student: FiLMStudentNet,
    anchor: FiLMStudentNet,
    world: dict,
    steps: int = 100,
    w_obs: float = 8.0,
    w_goal: float = 1.5,
    w_smooth_nav: float = 0.45,
    w_smooth_cam: float = 0.15,
    w_anchor_nav: float = 0.08,
    w_anchor_cam: float = 0.25,
    r_safe: float = 0.44,
    r_coll: float = 0.25,
    clear_thresh: float = 0.55,
    train_mode: bool = True,
):
    B = env.B
    dev = env.device
    pos = world["start"].clone()
    vel = torch.zeros(B, 3, device=dev)
    yaw = world["yaw0"].clone()
    cp = torch.zeros(B, device=dev)
    cy = torch.zeros(B, device=dev)
    h = torch.zeros(B, student.hidden, device=dev)
    h_ref = torch.zeros(B, anchor.hidden, device=dev)

    prev_a = None
    prev_d_min = None
    prev_ch0 = None
    reached = torch.zeros(B, dtype=torch.bool, device=dev)
    collided = torch.zeros(B, dtype=torch.bool, device=dev)

    loss_obs_acc = torch.zeros((), device=dev)
    loss_goal_acc = torch.zeros((), device=dev)
    loss_smooth_acc = torch.zeros((), device=dev)
    loss_anchor_acc = torch.zeros((), device=dev)
    nav_tv_sum = 0.0
    n_tv = 0
    min_d_ever = torch.full((B,), 10.0, device=dev)

    zeros_b = torch.zeros(B, device=dev)
    goal = world["goal"]
    prev_dist = torch.norm(goal - pos, dim=-1).detach()
    prev_vel = vel.detach()

    for t in range(steps):
        t_sim = t * env.dt
        obs_c = env.obs_centers_at(world, t_sim)
        # Approximate realistic quadrotor attitude tilt from horizontal acceleration (matches AirSim SimpleFlight tilt)
        with torch.no_grad():
            acc_w = (vel - prev_vel) / env.dt
            cy_a, sy_a = torch.cos(yaw), torch.sin(yaw)
            acc_fwd = cy_a * acc_w[:, 0] + sy_a * acc_w[:, 1]
            acc_left = -sy_a * acc_w[:, 0] + cy_a * acc_w[:, 1]
            # In FLU: +pitch tilts nose down (forward accel), +roll tilts right wing down (right accel = -left)
            pitch_est = (acc_fwd / 9.81).clamp(-0.25, 0.25)
            roll_est = (-acc_left / 9.81).clamp(-0.25, 0.25)
        R_body = euler_xyz_to_R_batch(roll_est, pitch_est, yaw)
        y_hi = env.render_student_depth(world, pos, R_body, cp, cy, obs_c)
        if student.in_ch == 3:
            depth_in, depth_1ch = depth_to_3ch_student(y_hi, prev_ch0)
            prev_ch0 = depth_1ch
        else:
            depth_1ch = F.adaptive_max_pool2d(y_hi, (12, 16))
            depth_in = depth_1ch
        state = env.build_state_12(pos, vel, R_body, goal, cp, cy)

        a, h = student.step(depth_in, state, h)
        with torch.no_grad():
            a_ref, h_ref = anchor.step(depth_1ch, state, h_ref)

        prev_vel = vel.detach()
        pos_next, vel_next, yaw_next, cp_next, cy_next = env.step_dynamics(world, pos, vel, yaw, cp, cy, a)

        # Evaluate obstacle clearance & goal progress on the post-step state
        obs_c_next = env.obs_centers_at(world, t_sim + env.dt)
        d_min, _ = env.min_clearance_and_dist(world, pos_next, obs_c_next)
        dist = torch.norm(goal - pos_next, dim=-1)

        with torch.no_grad():
            min_d_ever = torch.minimum(min_d_ever, d_min)
            collided = collided | ((d_min < r_coll) & (~reached))
            reached = reached | ((dist < 1.0) & (~collided))
            active_f = (~reached).float()

        # 1. DiffPhysDrone-style smooth collision barrier scaled by approach speed
        if prev_d_min is None:
            approach = torch.zeros_like(d_min)
        else:
            approach = F.relu((prev_d_min.detach() - d_min) / env.dt)
        # Softplus barrier starting at r_safe = 0.44 m + sharper quadratic wall below r_coll = 0.25 m
        pen_soft = F.softplus(18.0 * (r_safe - d_min)) / 18.0
        pen_hard = F.relu(r_coll + 0.05 - d_min) ** 2 * 6.0
        l_obs = ((pen_soft * (1.0 + 0.8 * approach) + pen_hard) * active_f).mean()

        # 2. Goal progress & clearance-adaptive cruise speed (fast in open space, learns to slow down in tight clutter!)
        progress = dist - prev_dist  # negative = getting closer
        to_goal = (goal - pos_next) / dist.clamp_min(1e-5).unsqueeze(-1)
        v_toward = (vel_next * to_goal).sum(dim=-1)
        if clear_thresh > 0.8:
            # Smooth learned clearance-adaptive speed target: 0.45x near tight gaps (<=0.45m) -> 1.0x when clear (>=clear_thresh)
            clear_frac = ((d_min.detach() - 0.40) / max(0.3, clear_thresh - 0.40)).clamp(0.0, 1.0)
            target_v = world["speed_scale"] * (0.45 + 0.50 * clear_frac)
            speed_pen = 0.25 * F.relu(target_v - v_toward) ** 2 + 0.15 * (1.0 - clear_frac) * F.relu(v_toward - target_v) ** 2
        else:
            target_v = world["speed_scale"] * 0.95
            clear_w = torch.sigmoid(8.0 * (d_min.detach() - clear_thresh))
            speed_pen = 0.25 * clear_w * F.relu(target_v - v_toward) ** 2
        l_goal = ((progress + 0.12 * dist + speed_pen) * active_f).mean()

        # 3. Temporal smoothness loss (eliminates student oscillation!)
        if prev_a is not None:
            da = a - prev_a
            l_sm_nav = ((da[:, 0:4] ** 2).mean(dim=-1) * active_f).mean()
            l_sm_cam = ((da[:, 4:6] ** 2).mean(dim=-1) * active_f).mean()
            loss_smooth_acc = loss_smooth_acc + w_smooth_nav * l_sm_nav + w_smooth_cam * l_sm_cam
            with torch.no_grad():
                nav_tv_sum += float(torch.norm(da[:, 0:4], dim=-1).mean().item())
                n_tv += 1

        # 4. Distance-gated anchor to pretrained student (free to dodge near obstacles, stays faithful in open space)
        far_w = torch.sigmoid(6.0 * (d_min.detach() - 0.70))
        l_anc_nav = (((a[:, 0:4] - a_ref[:, 0:4]) ** 2).mean(dim=-1) * far_w * active_f).mean()
        l_anc_cam = (((a[:, 4:6] - a_ref[:, 4:6]) ** 2).mean(dim=-1) * active_f).mean()
        loss_anchor_acc = loss_anchor_acc + w_anchor_nav * l_anc_nav + w_anchor_cam * l_anc_cam

        loss_obs_acc = loss_obs_acc + l_obs
        loss_goal_acc = loss_goal_acc + l_goal

        pos, vel, yaw, cp, cy = pos_next, vel_next, yaw_next, cp_next, cy_next
        prev_a = a
        prev_d_min = d_min
        prev_dist = dist.detach()

    inv_t = 1.0 / steps
    total = (w_obs * loss_obs_acc + w_goal * loss_goal_acc + loss_smooth_acc + loss_anchor_acc) * inv_t
    metrics = {
        "loss": float(total.item()),
        "l_obs": float((loss_obs_acc * inv_t).item()),
        "l_goal": float((loss_goal_acc * inv_t).item()),
        "l_smooth": float((loss_smooth_acc * inv_t).item()),
        "success": float(reached.float().mean().item()),
        "crash": float(collided.float().mean().item()),
        "collision_free": float((~collided).float().mean().item()),
        "nav_tv": round(nav_tv_sum / max(1, n_tv), 4),
    }
    return total, metrics


@torch.no_grad()
def evaluate_surrogate(env: DiffPhysActiveEnv, student: FiLMStudentNet, anchor: FiLMStudentNet, n_batches: int = 4, seed: int = 9999, loss_kw: dict = None):
    student.eval()
    gen = torch.Generator(device=env.device).manual_seed(seed)
    agg = {"success": 0.0, "crash": 0.0, "collision_free": 0.0, "nav_tv": 0.0, "l_obs": 0.0}
    kw = loss_kw or {}
    for _ in range(n_batches):
        w = env.reset_batch(gen)
        _, m = rollout_and_loss(env, student, anchor, w, steps=120, train_mode=False, **kw)
        for k in agg:
            agg[k] += m[k] / n_batches
    return {k: round(v, 4) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init_ckpt", default=DEFAULT_INIT_CKPT)
    ap.add_argument("--use_film", action="store_true", help="Enable Tejas's +576-param FiLM camera-angle conditioning")
    ap.add_argument("--in_ch", type=int, default=1, choices=[1, 3], help="1=maxpool, 3=[maxpool, avgpool, signed motion diff]")
    ap.add_argument("--post_median_noise", action="store_true", help="Train with post-3x3-median residual Gaussian noise only")
    ap.add_argument("--film_lr_mult", type=float, default=3.0, help="LR multiplier for zero-init FiLM & new conv stem params")
    ap.add_argument("--w_obs", type=float, default=8.0)
    ap.add_argument("--w_anchor_cam", type=float, default=0.25)
    ap.add_argument("--r_safe", type=float, default=0.44)
    ap.add_argument("--clear_thresh", type=float, default=0.55)
    ap.add_argument("--iters", type=int, default=450)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n_obs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_min", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="Output checkpoint .pt path")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    env = DiffPhysActiveEnv(
        batch_size=args.batch, n_obs=args.n_obs, device=args.device,
        post_median_noise=args.post_median_noise,
    )

    student = FiLMStudentNet.from_eduardo_ckpt(args.init_ckpt, use_film=args.use_film, in_ch=args.in_ch, device=args.device)
    anchor = FiLMStudentNet.from_eduardo_ckpt(args.init_ckpt, use_film=False, in_ch=1, device=args.device).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    loss_kw = dict(
        w_obs=args.w_obs, w_anchor_cam=args.w_anchor_cam,
        r_safe=args.r_safe, clear_thresh=args.clear_thresh,
    )
    n_params = sum(p.numel() for p in student.parameters())
    print(
        f"Device={dev} | use_film={args.use_film} | in_ch={args.in_ch} | post_med={args.post_median_noise} | "
        f"params={n_params:,} | B={args.batch} M={args.n_obs} T={args.steps}",
        flush=True,
    )

    # Zero-shot baseline score in surrogate before any fine-tuning
    eval0 = evaluate_surrogate(env, student, anchor, loss_kw=loss_kw)
    print(f"Iter   0 (init) | eval: {eval0}", flush=True)

    # Give zero-initialized FiLM (and conv.0 when in_ch==3) a higher LR so they wake up cleanly!
    boost_params = []
    if args.use_film:
        boost_params.extend(list(student.cam_film.parameters()))
    if args.in_ch > 1:
        boost_params.append(student.conv[0].weight)
    if boost_params:
        boost_ids = {id(p) for p in boost_params}
        base_params = [p for p in student.parameters() if id(p) not in boost_ids]
        opt = torch.optim.AdamW([
            {"params": base_params, "lr": args.lr},
            {"params": boost_params, "lr": args.lr * args.film_lr_mult},
        ], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=args.lr_min)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    best_score = eval0["success"] - 0.5 * eval0["crash"]
    best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
    history = [{"iter": 0, "eval": eval0}]

    t0 = time.time()
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    for it in range(1, args.iters + 1):
        student.train()
        world = env.reset_batch(gen)
        opt.zero_grad()
        loss, m = rollout_and_loss(env, student, anchor, world, steps=args.steps, **loss_kw)
        if not torch.isfinite(loss):
            print(f"WARN: non-finite loss at iter {it}, skipping step", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        opt.step()
        sched.step()

        if it % 25 == 0 or it == args.iters:
            ev = evaluate_surrogate(env, student, anchor, loss_kw=loss_kw)
            score = ev["success"] - 0.5 * ev["crash"] - 0.1 * ev["nav_tv"]
            film_norm = float(student.cam_film.weight.norm().item()) if args.use_film else 0.0
            elapsed = time.time() - t0
            print(
                f"Iter {it:4d}/{args.iters} ({elapsed:5.1f}s) | "
                f"train: loss={m['loss']:.3f} suc={m['success']*100:4.1f}% cra={m['crash']*100:4.1f}% tv={m['nav_tv']:.3f} | "
                f"eval: suc={ev['success']*100:4.1f}% cra={ev['crash']*100:4.1f}% tv={ev['nav_tv']:.3f} | "
                f"film_W={film_norm:.3f}",
                flush=True,
            )
            history.append({"iter": it, "train": m, "eval": ev, "film_w_norm": round(film_norm, 4)})
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
                torch.save({"model": best_state, "use_film": args.use_film, "in_ch": args.in_ch, "iter": it, "eval": ev, "args": vars(args)}, args.out)

    # Always save final + history
    final_path = args.out.replace(".pt", "_last.pt")
    torch.save({"model": {k: v.cpu() for k, v in student.state_dict().items()}, "use_film": args.use_film, "in_ch": args.in_ch, "iter": args.iters, "args": vars(args)}, final_path)
    with open(args.out.replace(".pt", "_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done in {time.time() - t0:.1f}s. Best checkpoint saved to {args.out} (score={best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
