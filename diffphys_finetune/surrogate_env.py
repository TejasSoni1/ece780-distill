"""Vectorized GPU differentiable physics surrogate of the NTNU active-perception navigation task.

Designed for fast DiffPhysDrone-style end-to-end fine-tuning of 515k-param recurrent students on an RTX 5070 Ti:
  - Differentiable 10 Hz quadrotor velocity-tracking kinematics (first-order Lee/SimpleFlight lag + yaw integration)
    with DiffPhysDrone temporal gradient decay (g <- g * grad_decay^dt).
  - Differentiable actuated pan-tilt camera servo (matching warp_sensor.py: tau in [0.2, 0.3], +-60/+-45 deg).
  - Fast forward-only batched analytical ray-OBB + ray-wall depth renderer (24x32 -> max-pool to 12x16 inverted depth)
    with domain randomization:
      * enclosed corridors (50-75 dense obstacles + panels) AND open-sky outdoor environments
      * dynamic smoothly moving obstacles (0.4-1.0 m/s)
      * realistic RealSense D455 depth noise, stereo holes, and close-range specular outliers
      * randomized speed scales (1.0 - 2.0 m/s), controller lag tau, and camera forward mount offset (0.10 - 0.32 m)
  - Exact analytical differentiable signed distance to every oriented obstacle & corridor wall for smooth
    DiffPhysDrone collision-barrier gradients.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

CAM_HFOV_RAD = math.radians(87.0)
CAM_PITCH_LIMIT = math.pi / 3.0
CAM_YAW_LIMIT = math.pi / 4.0
CAM_MAX_RATE = math.pi / 1.5
NEAR_M, FAR_M = 0.3, 10.0


class _GradDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, factor: float):
        ctx.factor = factor
        return x

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        return grad_output * ctx.factor, None


def grad_decay(x: Tensor, factor: float) -> Tensor:
    return _GradDecay.apply(x, factor)


def euler_xyz_to_R_batch(roll: Tensor, pitch: Tensor, yaw: Tensor) -> Tensor:
    """(...,) -> (..., 3, 3) R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)


class DiffPhysActiveEnv:
    """Batched GPU differentiable active-perception corridor simulator."""

    def __init__(
        self,
        batch_size: int = 64,
        n_obs: int = 50,
        render_hw: Tuple[int, int] = (24, 32),
        device: str = "cuda",
        dt: float = 0.1,
        grad_decay_alpha: float = 0.4,  # DiffPhysDrone default: decay = 0.4**dt per step
        post_median_noise: bool = False,
    ):
        self.B = batch_size
        self.M = n_obs
        self.H, self.W = render_hw
        self.device = torch.device(device)
        self.dt = dt
        self.decay_factor = float(grad_decay_alpha ** dt)
        self.post_median_noise = bool(post_median_noise)

        # Precompute camera-frame unit rays in FLU (+x optical axis, +y left, +z up)
        fx = (self.W / 2.0) / math.tan(CAM_HFOV_RAD / 2.0)
        fy = fx * (self.H / (self.W * 135.0 / 240.0))  # preserve exact 87x56.2 deg FOV
        us = torch.arange(self.W, device=self.device, dtype=torch.float32) + 0.5
        vs = torch.arange(self.H, device=self.device, dtype=torch.float32) + 0.5
        vv, uu = torch.meshgrid(vs, us, indexing="ij")
        rx = torch.ones_like(uu)
        ry = -(uu - self.W / 2.0) / fx
        rz = -(vv - self.H / 2.0) / fy
        norms = torch.sqrt(rx * rx + ry * ry + rz * rz)
        # (R, 3) unit rays in camera FLU, and cos_theta = 1 / norm to convert ray range -> planar depth
        self.rays_cam = torch.stack([rx / norms, ry / norms, rz / norms], dim=-1).reshape(-1, 3)
        self.ray_cos = (1.0 / norms).reshape(-1)  # (R,)

        # Exact Aerial Gym primitive half-extents (m): plate05, plate10, rod20, cube04, panel
        self.prim_half = torch.tensor([
            [0.05, 0.25, 0.25],
            [0.05, 0.50, 0.50],
            [0.05, 0.05, 1.00],
            [0.20, 0.20, 0.20],
            [0.06, 0.60, 1.50],
        ], device=self.device, dtype=torch.float32)

    def reset_batch(self, gen: torch.Generator = None) -> Dict[str, Tensor]:
        """Sample a diverse batch of B randomized worlds (dense static, moving obstacles, outdoor, noisy depth, varied speed)."""
        B, M, dev = self.B, self.M, self.device
        u = lambda *shape: torch.rand(shape, device=dev, generator=gen)

        # Corridor bounds [10,12] x [5,8] x [4,6] m
        lo = torch.stack([-5.0 - u(B) * 1.0, -2.5 - u(B) * 1.5, -2.0 - u(B) * 1.0], dim=-1)
        hi = torch.stack([ 5.0 + u(B) * 1.0,  2.5 + u(B) * 1.5,  2.0 + u(B) * 1.0], dim=-1)
        ext = hi - lo

        # 20% outdoor worlds (walls & ceiling moved far away, floor kept)
        is_outdoor = u(B) < 0.20
        wall_lo = lo.clone()
        wall_hi = hi.clone()
        wall_lo[is_outdoor, 0] = -40.0
        wall_lo[is_outdoor, 1] = -40.0
        wall_hi[is_outdoor, 0] =  40.0
        wall_hi[is_outdoor, 1] =  40.0
        wall_hi[is_outdoor, 2] =  40.0

        # Start & goal matching paper §III.D
        s_rat = torch.stack([0.10 + u(B) * 0.10, 0.15 + u(B) * 0.70, 0.20 + u(B) * 0.60], dim=-1)
        g_rat = torch.stack([0.90 + u(B) * 0.04, 0.12 + u(B) * 0.76, 0.15 + u(B) * 0.70], dim=-1)
        start = lo + s_rat * ext
        goal = lo + g_rat * ext
        yaw0 = (u(B) * 2.0 - 1.0) * (math.pi / 2.0)

        # Sample M oriented boxes per env (last 3 are tall panels on 60% of envs)
        o_rat = torch.stack([0.26 + u(B, M) * 0.58, 0.05 + u(B, M) * 0.90, 0.05 + u(B, M) * 0.90], dim=-1)
        obs_c0 = lo[:, None, :] + o_rat * ext[:, None, :]
        # Choose primitive types (0..3 uniformly, last 3-5 indices biased to tall panels type 4 when M>=60)
        ptype = torch.randint(0, 4, (B, M), device=dev, generator=gen)
        if M >= 5:
            n_pan = 5 if M >= 75 else 3
            has_panels = u(B) < 0.65
            ptype[has_panels, -n_pan:] = 4
        half_ext = self.prim_half[ptype]  # (B, M, 3)

        # Active obstacle count curriculum per env: spans std30 -> dense50 -> extreme85
        lo_active = 22 if M >= 70 else max(15, M // 2)
        n_active = torch.randint(lo_active, M + 1, (B, 1), device=dev, generator=gen)
        active_mask = torch.arange(M, device=dev)[None, :] < n_active
        # Keep start/goal clearance bubbles (1.4 m / 1.1 m)
        d_s = torch.norm(obs_c0 - start[:, None, :], dim=-1)
        d_g = torch.norm(obs_c0 - goal[:, None, :], dim=-1)
        half_r = torch.norm(half_ext, dim=-1)
        clear_mask = (d_s > 1.35 + half_r) & (d_g > 1.05 + half_r) & active_mask
        obs_c0 = torch.where(clear_mask[..., None], obs_c0, torch.full_like(obs_c0, 100.0))

        # Random 3D rotations (panels upright yaw-only)
        roll_o = (u(B, M) * 2.0 - 1.0) * math.pi
        pitch_o = (u(B, M) * 2.0 - 1.0) * math.pi
        yaw_o = (u(B, M) * 2.0 - 1.0) * math.pi
        is_panel = (ptype == 4)
        roll_o = torch.where(is_panel, torch.zeros_like(roll_o), roll_o)
        pitch_o = torch.where(is_panel, torch.zeros_like(pitch_o), pitch_o)
        obs_R = euler_xyz_to_R_batch(roll_o, pitch_o, yaw_o)  # (B, M, 3, 3)

        # Dynamic moving obstacles on 35% of envs (first 10 active obstacles oscillate laterally at 0.5-1.0 m/s)
        is_dyn_env = u(B) < 0.35
        mov_mask = is_dyn_env[:, None] & (torch.arange(M, device=dev)[None, :] < min(10, M)) & clear_mask
        obs_amp = torch.zeros(B, M, 3, device=dev)
        obs_amp[..., 1] = torch.where(mov_mask, 1.0 + u(B, M) * 1.4, torch.zeros(B, M, device=dev))
        obs_amp[..., 2] = torch.where(mov_mask, u(B, M) * 0.5, torch.zeros(B, M, device=dev))
        obs_omega = 0.5 + u(B, M) * 0.5
        obs_phase = u(B, M) * (2.0 * math.pi)

        # Domain-randomized drone & sensor parameters
        tau_vel = 0.22 + u(B, 1) * 0.23           # [0.22, 0.45] s (covers AirSim kp=0.5 & Aerial Gym Lee)
        tau_cam = 0.20 + u(B) * 0.10              # [0.20, 0.30] s
        # Speed scale: 70% standard 1.0 m/s, 30% agile 1.2-2.0 m/s
        is_fast = u(B) < 0.30
        speed_scale = torch.where(is_fast, 1.2 + u(B) * 0.8, torch.ones(B, device=dev))
        # Camera mount x offset bridging Aerial Gym (0.10 m) and AirSim 0.5x (0.30 m)
        cam_mount = torch.zeros(B, 3, device=dev)
        cam_mount[:, 0] = 0.10 + u(B) * 0.22
        # Noise level per env: 50% clean, 50% RealSense D455 noise + dropout + close outliers
        has_noise = u(B) < 0.50

        return {
            "lo": lo, "hi": hi, "wall_lo": wall_lo, "wall_hi": wall_hi,
            "start": start, "goal": goal, "yaw0": yaw0,
            "obs_c0": obs_c0, "obs_half": half_ext, "obs_R": obs_R,
            "obs_amp": obs_amp, "obs_omega": obs_omega, "obs_phase": obs_phase,
            "tau_vel": tau_vel, "tau_cam": tau_cam, "speed_scale": speed_scale,
            "cam_mount": cam_mount, "has_noise": has_noise,
        }

    def obs_centers_at(self, world: Dict[str, Tensor], t_sim: float) -> Tensor:
        c = world["obs_c0"]
        amp = world["obs_amp"]
        if amp.abs().max() == 0:
            return c
        ph = world["obs_omega"] * t_sim + world["obs_phase"]
        shift = torch.stack([
            amp[..., 0] * torch.sin(ph),
            amp[..., 1] * torch.sin(ph),
            amp[..., 2] * torch.cos(ph),
        ], dim=-1)
        out = c + shift
        # Keep moving centers inside corridor bounds (leave inactive obstacles at 100.0 untouched)
        active = c[..., 0] < 50.0
        clamped = torch.max(torch.min(out, world["hi"][:, None, :] - 0.3), world["lo"][:, None, :] + 0.3)
        return torch.where(active[..., None], clamped, c)

    @torch.no_grad()
    def render_student_depth(
        self,
        world: Dict[str, Tensor],
        pos: Tensor,
        R_body: Tensor,
        cam_pitch: Tensor,
        cam_yaw: Tensor,
        obs_c: Tensor,
    ) -> Tensor:
        """Forward-only vectorized analytical ray-OBB + ray-wall planar depth -> (B, 1, 12, 16) student input."""
        B, M, R_n = self.B, self.M, self.rays_cam.shape[0]
        # Camera world pose
        R_cam_loc = euler_xyz_to_R_batch(torch.zeros_like(cam_pitch), cam_pitch, cam_yaw)  # (B, 3, 3)
        R_cam_w = torch.bmm(R_body, R_cam_loc)  # (B, 3, 3)
        cam_pos = pos + torch.bmm(R_body, world["cam_mount"].unsqueeze(-1)).squeeze(-1)  # (B, 3)
        # World ray directions: (B, R, 3)
        rd_w = torch.einsum("bij,rj->bri", R_cam_w, self.rays_cam)

        # 1. Ray-wall intersection (axis-aligned box [wall_lo, wall_hi])
        inv_rd = 1.0 / torch.where(rd_w.abs() > 1e-6, rd_w, torch.full_like(rd_w, 1e-6))
        t_lo = (world["wall_lo"][:, None, :] - cam_pos[:, None, :]) * inv_rd
        t_hi = (world["wall_hi"][:, None, :] - cam_pos[:, None, :]) * inv_rd
        t_wall_axis = torch.maximum(t_lo, t_hi)  # inside the box, exit plane is the positive hit
        t_wall = t_wall_axis.min(dim=-1).values.clamp(0.05, FAR_M * 1.5)  # (B, R)

        # 2. Ray-OBB intersection (batched slab test in each OBB's local frame)
        # ro_loc = R_obs^T @ (cam_pos - obs_c): (B, M, 3)
        diff = cam_pos[:, None, :] - obs_c  # (B, M, 3)
        obs_RT = world["obs_R"].transpose(-1, -2)  # (B, M, 3, 3)
        ro_loc = torch.einsum("bmij,bmj->bmi", obs_RT, diff)  # (B, M, 3)
        rd_loc = torch.einsum("bmij,brj->bmri", obs_RT, rd_w)  # (B, M, R, 3)
        inv_loc = 1.0 / torch.where(rd_loc.abs() > 1e-6, rd_loc, torch.full_like(rd_loc, 1e-6))
        h_ext = world["obs_half"][:, :, None, :]  # (B, M, 1, 3)
        t1 = (-h_ext - ro_loc[:, :, None, :]) * inv_loc
        t2 = ( h_ext - ro_loc[:, :, None, :]) * inv_loc
        tmin = torch.minimum(t1, t2).max(dim=-1).values  # (B, M, R)
        tmax = torch.maximum(t1, t2).min(dim=-1).values  # (B, M, R)
        hit = (tmax >= torch.clamp_min(tmin, 0.0)) & (tmax > 0.05)
        t_hit = torch.where(hit, torch.clamp_min(tmin, 0.05), torch.full_like(tmin, FAR_M * 1.5))
        t_obs = t_hit.min(dim=1).values  # (B, R)

        t_min = torch.minimum(t_wall, t_obs)
        # Convert ray range -> planar depth along optical axis
        depth_m = (t_min * self.ray_cos[None, :]).reshape(B, 1, self.H, self.W)

        # Inject RealSense D455 noise on noisy subset
        noisy = world["has_noise"][:, None, None, None]
        if noisy.any():
            d_c = depth_m.clamp(0.2, FAR_M)
            d_n = d_c + torch.randn_like(d_c) * (0.010 * d_c * d_c)
            if self.post_median_noise:
                # Post-3x3-median residual: quadratic stereo jitter + rare 0.15% surviving outlier pairs (no fake walls!)
                u = torch.rand_like(d_c)
                out_m = u < 0.0015
                d_n = torch.where(out_m, 0.5 + torch.rand_like(d_n) * 2.5, d_n)
            else:
                u = torch.rand_like(d_c)
                d_n = torch.where(u < 0.03, torch.full_like(d_n, 0.05), d_n)
                out_m = (u >= 0.03) & (u < 0.045)
                d_n = torch.where(out_m, 0.4 + torch.rand_like(d_n) * 2.1, d_n)
            depth_m = torch.where(noisy, d_n.clamp(0.05, FAR_M), depth_m)

        # Exact depth_to_student preprocessing (matching third_party/eduardo_distill/student_obs.py)
        d_norm = depth_m.clamp(0.0, FAR_M) / FAR_M
        d_norm = torch.where(depth_m < 0.2, torch.full_like(d_norm, -1.0), d_norm)
        D = torch.where(d_norm < 0, torch.full_like(d_norm, NEAR_M), d_norm * FAR_M).clamp(NEAR_M, FAR_M)
        y = (FAR_M - D) / (FAR_M - NEAR_M)
        return y  # caller pools to (12,16) or builds 3-ch [max, avg, motion_diff]

    @torch.no_grad()
    def render_student_depth_pooled(
        self,
        world: Dict[str, Tensor],
        pos: Tensor,
        R_body: Tensor,
        cam_pitch: Tensor,
        cam_yaw: Tensor,
        obs_c: Tensor,
    ) -> Tensor:
        y = self.render_student_depth(world, pos, R_body, cam_pitch, cam_yaw, obs_c)
        return F.adaptive_max_pool2d(y, (12, 16))

    def min_clearance_and_dist(self, world: Dict[str, Tensor], pos: Tensor, obs_c: Tensor) -> Tuple[Tensor, Tensor]:
        """Exact differentiable Euclidean distance from drone pos (B,3) to nearest OBB obstacle and nearest wall."""
        # 1. Exact point-to-OBB distance
        diff = pos[:, None, :] - obs_c  # (B, M, 3)
        p_loc = torch.einsum("bmji,bmj->bmi", world["obs_R"], diff)  # R^T @ diff
        q = torch.abs(p_loc) - world["obs_half"]
        outside = torch.norm(F.relu(q), dim=-1)  # >0 outside, 0 inside
        inside = torch.clamp_max(q.max(dim=-1).values, 0.0)  # <0 inside
        d_obb = (outside + inside).min(dim=-1).values  # (B,)

        # 2. Exact distance to enclosing walls / floor / ceiling
        d_wlo = (pos - world["wall_lo"]).min(dim=-1).values
        d_whi = (world["wall_hi"] - pos).min(dim=-1).values
        d_wall = torch.minimum(d_wlo, d_whi)  # (B,)

        return torch.minimum(d_obb, d_wall), d_obb

    def build_state_12(
        self,
        pos: Tensor,
        vel: Tensor,
        R_body: Tensor,
        goal: Tensor,
        cam_pitch: Tensor,
        cam_yaw: Tensor,
    ) -> Tensor:
        """Exact 12-d FLU body-frame student state matching distill/student_obs.py."""
        RT = R_body.transpose(-1, -2)
        vel_b = torch.bmm(RT, vel.unsqueeze(-1)).squeeze(-1)
        g_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(pos)
        g_b = torch.bmm(RT, g_w.unsqueeze(-1)).squeeze(-1)
        goal_b = torch.bmm(RT, (goal - pos).unsqueeze(-1)).squeeze(-1)
        dist = torch.norm(goal_b, dim=-1, keepdim=True)
        goal_u = goal_b / dist.clamp_min(1e-6)
        dist_n = (dist / 10.0).clamp(0.0, 1.5)
        return torch.cat([
            vel_b, g_b, goal_u, dist_n,
            (cam_pitch / CAM_PITCH_LIMIT).unsqueeze(-1),
            (cam_yaw / CAM_YAW_LIMIT).unsqueeze(-1),
        ], dim=-1)

    def step_dynamics(
        self,
        world: Dict[str, Tensor],
        pos: Tensor,
        vel: Tensor,
        yaw: Tensor,
        cam_pitch: Tensor,
        cam_yaw: Tensor,
        a_norm: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Differentiable 10 Hz quadrotor + servo transition with DiffPhysDrone temporal gradient decay."""
        # Action transform (differentiable)
        v_raw = a_norm[:, 0:3]
        v_mag = torch.sqrt((v_raw * v_raw).sum(dim=-1, keepdim=True) + 1e-8)
        scale = torch.clamp(1.0 / v_mag, max=1.0)
        v_veh = v_raw * scale * world["speed_scale"].unsqueeze(-1)
        yaw_rate = a_norm[:, 3] * torch.clamp(world["speed_scale"], max=1.5)
        tgt_p = a_norm[:, 4] * CAM_PITCH_LIMIT
        tgt_y = a_norm[:, 5] * CAM_YAW_LIMIT

        # Rotate vehicle-frame velocity into world FLU
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        vx_w = cy * v_veh[:, 0] - sy * v_veh[:, 1]
        vy_w = sy * v_veh[:, 0] + cy * v_veh[:, 1]
        vz_w = v_veh[:, 2]
        v_cmd = torch.stack([vx_w, vy_w, vz_w], dim=-1)

        # First-order velocity tracking + trapezoidal position update
        alpha = (self.dt / world["tau_vel"]).clamp(0.1, 0.95)
        vel_next = vel + alpha * (v_cmd - vel)
        pos_next = pos + 0.5 * (vel + vel_next) * self.dt
        yaw_next = yaw + yaw_rate * self.dt

        # First-order camera servo update
        rp = ((tgt_p - cam_pitch) / world["tau_cam"]).clamp(-CAM_MAX_RATE, CAM_MAX_RATE)
        ry = ((tgt_y - cam_yaw) / world["tau_cam"]).clamp(-CAM_MAX_RATE, CAM_MAX_RATE)
        cp_next = (cam_pitch + rp * self.dt).clamp(-CAM_PITCH_LIMIT, CAM_PITCH_LIMIT)
        cy_next = (cam_yaw + ry * self.dt).clamp(-CAM_YAW_LIMIT, CAM_YAW_LIMIT)

        # Temporal gradient decay (DiffPhysDrone)
        pos_next = grad_decay(pos_next, self.decay_factor)
        vel_next = grad_decay(vel_next, self.decay_factor)
        yaw_next = grad_decay(yaw_next, self.decay_factor)
        return pos_next, vel_next, yaw_next, cp_next, cy_next
