"""Cheap batched mock of the Aerial Gym active-camera navigation task, for unit tests of the DAgger pipeline.

It reproduces the *interface and the semantics that matter for correctness*, not the physics:
  - same observation keys/shapes/value conventions as the real task (state 21, dce 64, grid 1x21^3 {0,1,2}, depth)
  - the occupancy grid is an ENV property, accumulated from the depth rays of the camera pose actually executed
    (so shadow-mode teachers see the grid of the student's trajectory, as in Aerial Gym)
  - the camera follows first-order servo dynamics driven by the executed camera commands
  - auto-reset inside step(); the returned obs is the first obs of the new episode
  - success only evaluated at truncation (within 1 m of goal), crash terminates, timeout otherwise
  - prev-action field = executed transformed action, NOT zeroed on reset (upstream quirk)
  - obs tensors are overwritten IN PLACE every step (to catch consumers that forget to clone)
Geometry: corridor along +x with spherical obstacles; kinematic point mass with first-order velocity tracking;
no roll/pitch (roll/pitch obs = small noise). Everything is vectorised torch, CPU-friendly for N ~ 8.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import Tensor


def action_transform(a: Tensor) -> Tensor:
    """Aerial Gym task_config.action_transformation_function (navigation_active_camera_task_config.py)."""
    c = a.clamp(-1.0, 1.0).clone()
    vmag = c[:, 0:3].norm(dim=1, keepdim=True)
    c[:, 0:3] = c[:, 0:3] * torch.clamp(1.0 / (vmag + 1e-6), max=1.0)
    c[:, 4] = c[:, 4] * math.pi / 3.0
    c[:, 5] = c[:, 5] * math.pi / 4.0
    return c


class MockNavEnv:
    def __init__(self, num_envs=8, n_obstacles=6, img_hw=(36, 64), episode_len=60, seed=0,
                 grid_res=0.1, map_size=(8.0, 4.0, 3.0), ray_samples=24, device="cpu"):
        self.num_envs, self.K, self.H, self.W = num_envs, n_obstacles, img_hw[0], img_hw[1]
        self.T, self.dt, self.device = episode_len, 0.1, torch.device(device)
        self.res, self.map_size, self.S = grid_res, map_size, ray_samples
        self.g = torch.Generator(device="cpu").manual_seed(seed)
        self.dims = tuple(int(round(s / grid_res)) + 1 for s in map_size)  # map covers [0,X]x[-Y/2,Y/2]x[-Z/2,Z/2]
        self.map = torch.zeros(num_envs, *self.dims, device=self.device)  # 0 unknown, 1 free, 2 occupied
        # fixed random projection standing in for the DCE
        self.dce_proj = torch.randn(self.H * self.W // 16, 64, generator=self.g).to(self.device) / 12.0
        # camera ray directions in camera frame (x fwd, y left, z up), HFOV 87 deg
        hf = math.tan(math.radians(87.0) / 2)
        vf = hf * self.H / self.W
        ys = torch.linspace(hf, -hf, self.W)
        zs = torch.linspace(vf, -vf, self.H)
        zz, yy = torch.meshgrid(zs, ys, indexing="ij")
        d = torch.stack([torch.ones_like(yy), yy, zz], -1)
        self.rays_cam = (d / d.norm(dim=-1, keepdim=True)).reshape(-1, 3).to(self.device)  # (R,3)
        self.depth_scale = d.reshape(-1, 3)[:, 0].to(self.device) / d.reshape(-1, 3).norm(dim=-1).to(self.device)
        n = num_envs
        z = lambda *s: torch.zeros(n, *s, device=self.device)  # noqa: E731
        self.p, self.v, self.goal = z(3), z(3), z(3)
        self.yaw, self.yaw_rate, self.cam, self.tau = z(), z(), z(2), z()
        self.obst = z(self.K, 4)
        self.steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.last_action = z(6)
        self._obs = {"state": z(21), "dce": z(64), "grid": z(1, 21, 21, 21), "depth": z(1, self.H, self.W)}
        self.reset()

    # -------------------------------------------------------------------------------------------- reset
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g).to(self.device)

    def _reset_idx(self, ids: Tensor):
        k = len(ids)
        if k == 0:
            return
        X, Y, Z = self.map_size
        self.p[ids] = torch.stack([0.6 + 0.4 * self._rand(k), (self._rand(k) - 0.5) * 0.6 * Y, (self._rand(k) - 0.5) * 0.4 * Z], 1)
        self.goal[ids] = torch.stack([X - 1.0 - 0.3 * self._rand(k), (self._rand(k) - 0.5) * 0.6 * Y, (self._rand(k) - 0.5) * 0.4 * Z], 1)
        self.v[ids] = 0
        self.yaw[ids] = (self._rand(k) - 0.5) * math.pi / 2
        self.yaw_rate[ids] = 0
        self.cam[ids] = 0
        self.tau[ids] = 0.2 + 0.1 * self._rand(k)
        c = torch.stack([1.8 + (X - 3.6) * self._rand(k, self.K), (self._rand(k, self.K) - 0.5) * Y,
                         (self._rand(k, self.K) - 0.5) * Z, 0.25 + 0.35 * self._rand(k, self.K)], -1)
        self.obst[ids] = c
        self.steps[ids] = 0
        self.map[ids] = 0

    def reset(self) -> Dict[str, Tensor]:
        self._reset_idx(torch.arange(self.num_envs, device=self.device))
        self._render_and_map()
        return self._build_obs()

    # -------------------------------------------------------------------------------------------- geometry
    def _cam_rot(self) -> Tensor:
        """World-from-camera rotation (N,3,3): yaw(body+cam_yaw) then pitch(cam_pitch)."""
        yaw = self.yaw + self.cam[:, 1]
        pit = -self.cam[:, 0]  # positive pitch command = look down (sign convention irrelevant for the mock)
        cy, sy, cp, sp = torch.cos(yaw), torch.sin(yaw), torch.cos(pit), torch.sin(pit)
        o, l = torch.zeros_like(cy), torch.ones_like(cy)
        Rz = torch.stack([cy, -sy, o, sy, cy, o, o, o, l], -1).reshape(-1, 3, 3)
        Ry = torch.stack([cp, o, sp, o, l, o, -sp, o, cp], -1).reshape(-1, 3, 3)
        return Rz @ Ry

    def _raycast(self) -> Tuple[Tensor, Tensor]:
        """Returns ray directions in world (N,R,3) and range to first sphere/wall hit (N,R), capped at 10 m."""
        rd = torch.einsum("nij,rj->nri", self._cam_rot(), self.rays_cam)
        ro = self.p[:, None, :]
        oc = ro[:, :, None, :] - self.obst[:, None, :, :3]                       # (N,1,K,3)
        b = (rd[:, :, None, :] * oc).sum(-1)                                     # (N,R,K)
        c = (oc * oc).sum(-1) - self.obst[:, None, :, 3] ** 2
        disc = b * b - c
        t = -b - torch.sqrt(disc.clamp_min(0))
        t = torch.where((disc > 0) & (t > 0), t, torch.full_like(t, 1e3))
        rng = t.min(-1).values
        # corridor walls (y = +-Y/2, z = +-Z/2, x = X + 0.5)
        X, Y, Z = self.map_size
        for axis, bound in ((1, Y / 2), (2, Z / 2)):
            for sgn in (1.0, -1.0):
                den = rd[..., axis] * sgn
                tw = (bound - sgn * ro[..., axis]) / den.where(den.abs() > 1e-6, torch.full_like(den, 1e-6))
                rng = torch.minimum(rng, torch.where(tw > 0, tw, torch.full_like(tw, 1e3)))
        return rd, rng.clamp(max=1e3)

    def _render_and_map(self):
        rd, rng = self._raycast()
        depth = rng * self.depth_scale[None]
        depth = torch.where(rng > 10.0, torch.full_like(depth, 10.0), depth)
        d = (depth / 10.0)
        d = torch.where(depth < 0.2, torch.full_like(d, -1.0), d)
        self._obs["depth"][:] = d.reshape(-1, 1, self.H, self.W)
        # occupancy accumulation (free along ray up to min(hit, 5 m), occupied at hit if < 10 m), max-merge
        free_len = rng.clamp(max=5.0)
        s = torch.linspace(0, 1, self.S, device=self.device)
        pts = self.p[:, None, None, :] + rd[:, :, None, :] * (free_len[..., None, None] * s[None, None, :, None])
        self._scatter_max(pts.reshape(self.num_envs, -1, 3), 1)
        hit = self.p[:, None, :] + rd * rng[..., None]
        hit_ok = rng < 10.0
        self._scatter_max(hit, 2, mask=hit_ok)

    def _world_to_idx(self, pts: Tensor) -> Tensor:
        X, Y, Z = self.map_size
        off = torch.tensor([0.0, Y / 2, Z / 2], device=self.device)
        idx = ((pts + off) / self.res).round().long()
        hi = torch.tensor(self.dims, device=self.device) - 1
        return torch.minimum(idx.clamp_min(0), hi)

    def _scatter_max(self, pts: Tensor, value: int, mask: Tensor = None):
        idx = self._world_to_idx(pts)
        dx, dy, dz = self.dims
        flat = (idx[..., 0] * dy + idx[..., 1]) * dz + idx[..., 2]
        m = self.map.view(self.num_envs, -1)
        vals = torch.full(flat.shape, float(value), device=self.device)
        if mask is not None:
            vals = torch.where(mask, vals, torch.zeros_like(vals))
        m.scatter_reduce_(1, flat, vals, reduce="amax", include_self=True)  # duplicate-safe max-merge

    def _local_grid(self) -> Tensor:
        r = torch.arange(21, device=self.device, dtype=torch.float32) - 10
        gx, gy, gz = torch.meshgrid(r, r, r, indexing="ij")
        loc = torch.stack([gx, gy, gz], -1).reshape(-1, 3) * self.res                # body-frame offsets
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        wx = loc[None, :, 0] * cy[:, None] - loc[None, :, 1] * sy[:, None]
        wy = loc[None, :, 0] * sy[:, None] + loc[None, :, 1] * cy[:, None]
        world = torch.stack([wx, wy, loc[None, :, 2].expand_as(wx)], -1) + self.p[:, None, :]
        idx = self._world_to_idx(world)
        dx, dy, dz = self.dims
        flat = (idx[..., 0] * dy + idx[..., 1]) * dz + idx[..., 2]
        vals = self.map.view(self.num_envs, -1).gather(1, flat)
        return vals.reshape(self.num_envs, 1, 21, 21, 21).float()

    def _build_obs(self) -> Dict[str, Tensor]:
        to_goal = self.goal - self.p
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        gx = to_goal[:, 0] * cy + to_goal[:, 1] * sy
        gy = -to_goal[:, 0] * sy + to_goal[:, 1] * cy
        vec = torch.stack([gx, gy, to_goal[:, 2]], 1)
        dist = vec.norm(dim=1, keepdim=True)
        bv = torch.stack([self.v[:, 0] * cy + self.v[:, 1] * sy, -self.v[:, 0] * sy + self.v[:, 1] * cy, self.v[:, 2]], 1)
        st = self._obs["state"]
        st[:, 0:3] = vec / dist.clamp_min(1e-6)
        st[:, 3:4] = dist
        st[:, 4:6] = 0.1 * (self._rand(self.num_envs, 2) - 0.5)
        st[:, 6] = 0
        st[:, 7:10] = bv
        st[:, 10:13] = 0
        st[:, 12] = self.yaw_rate
        st[:, 13:19] = self.last_action
        st[:, 19:21] = self.cam
        pooled = torch.nn.functional.avg_pool2d(self._obs["depth"], 4).reshape(self.num_envs, -1)
        self._obs["dce"][:] = torch.tanh(pooled @ self.dce_proj) + 0.01 * torch.randn(self.num_envs, 64, generator=self.g).to(self.device)
        self._obs["grid"][:] = self._local_grid()
        return self._obs  # NOTE: same tensors every step, overwritten in place

    # -------------------------------------------------------------------------------------------- step
    def step(self, action: Tensor):
        a = action_transform(action.to(self.device).float())
        self.last_action[:] = a
        cy, sy = torch.cos(self.yaw), torch.sin(self.yaw)
        v_cmd = torch.stack([a[:, 0] * cy - a[:, 1] * sy, a[:, 0] * sy + a[:, 1] * cy, a[:, 2]], 1)
        self.v = self.v + (v_cmd - self.v) * (self.dt / 0.2)
        self.p = self.p + self.v * self.dt
        self.yaw_rate = a[:, 3]
        self.yaw = self.yaw + self.yaw_rate * self.dt
        rate = ((a[:, 4:6] - self.cam) / self.tau[:, None]).clamp(-2 * math.pi / 3, 2 * math.pi / 3)
        self.cam = self.cam + rate * self.dt
        self.cam[:, 0] = self.cam[:, 0].clamp(-math.pi / 3, math.pi / 3)
        self.cam[:, 1] = self.cam[:, 1].clamp(-math.pi / 4, math.pi / 4)
        self.steps += 1
        X, Y, Z = self.map_size
        d_obs = (self.p[:, None, :] - self.obst[..., :3]).norm(dim=-1) - self.obst[..., 3]
        crash = (d_obs.min(-1).values < 0.15) | (self.p[:, 1].abs() > Y / 2 - 0.15) | (self.p[:, 2].abs() > Z / 2 - 0.15)
        trunc = (self.steps >= self.T) & ~crash
        near = (self.goal - self.p).norm(dim=1) < 1.0
        info = {"successes": trunc & near, "crashes": crash.clone(), "timeouts": trunc & ~near,
                "exploration": (self.map > 0).float().mean(dim=(1, 2, 3))}
        done = crash | trunc
        self._reset_idx(done.nonzero(as_tuple=False).squeeze(-1))
        self._render_and_map()
        return self._build_obs(), crash, trunc, info
