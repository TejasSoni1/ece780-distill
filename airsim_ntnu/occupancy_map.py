"""Standalone CPU occupancy-grid mapper matching NTNU's Warp kernel & local grid extractor.

Supports both the standard 12x8x6 m corridor (121x81x61 @ 0.1 m) and arbitrary larger arenas
(e.g. 20 m long corridors or 12x12 m L-turn corridors) at exact 0.1 m voxel resolution.
"""
from __future__ import annotations

import math
import time
from typing import Optional, Tuple

import numpy as np

from airsim_ntnu.frames import CAM_HEIGHT, CAM_HFOV_DEG, CAM_MAX_RANGE, CAM_MIN_RANGE, CAM_WIDTH

GRID_SHAPE = (121, 81, 61)
BOX_MIN = np.array([-6.0, -4.0, -3.0], dtype=np.float32)
BOX_MAX = np.array([6.0, 4.0, 3.0], dtype=np.float32)
VOXEL_RES = 0.1
LOCAL_SIZE = 21
LOCAL_RES = 0.1
FREE_MAX_RANGE = 5.0


class OccupancyMapper:
    def __init__(
        self,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        hfov_deg: float = CAM_HFOV_DEG,
        pixel_stride: int = 2,
        n_free_steps: int = 51,
        clamp_no_hit_occupied: bool = False,
        box_min: Tuple[float, float, float] = (-6.0, -4.0, -3.0),
        box_max: Tuple[float, float, float] = (6.0, 4.0, 3.0),
    ):
        self.width = width
        self.height = height
        self.hfov_deg = hfov_deg
        self.pixel_stride = pixel_stride
        self.n_free_steps = n_free_steps
        self.clamp_no_hit_occupied = clamp_no_hit_occupied

        # Precompute camera-frame unit rays & planar-depth-to-range multipliers in FLU
        hfov = math.radians(hfov_deg)
        fx = (width / 2.0) / math.tan(hfov / 2.0)
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        us = np.arange(0, width, pixel_stride, dtype=np.float32)
        vs = np.arange(0, height, pixel_stride, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        rx = np.ones_like(uu)
        ry = -(uu - cx) / fx
        rz = -(vv - cy) / fy
        norms = np.sqrt(rx * rx + ry * ry + rz * rz)
        self._ray_norm = norms.reshape(-1).astype(np.float32)
        self._rays_cam = np.stack([rx / norms, ry / norms, rz / norms], axis=-1).reshape(-1, 3).astype(np.float32)
        self._free_t = np.linspace(0.0, 1.0, n_free_steps, dtype=np.float32)

        # Precompute local 21x21x21 offsets in body FLU frame (matching task.position_base)
        coords = (np.arange(LOCAL_SIZE, dtype=np.float32) - (LOCAL_SIZE // 2)) * LOCAL_RES
        gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
        self._local_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)

        self.configure_bounds(box_min, box_max)

    def configure_bounds(self, box_min: Tuple[float, float, float], box_max: Tuple[float, float, float]):
        """Configure global occupancy volume at exact 0.1 m resolution covering [box_min, box_max]."""
        bmin = np.asarray(box_min, dtype=np.float32)
        bmax = np.asarray(box_max, dtype=np.float32)
        if hasattr(self, "box_min") and np.allclose(self.box_min, bmin) and np.allclose(self.box_max, bmax):
            self.reset()
            return
        self.box_min = bmin
        self.box_max = bmax
        ext = bmax - bmin
        nx = int(round(float(ext[0]) / VOXEL_RES)) + 1
        ny = int(round(float(ext[1]) / VOXEL_RES)) + 1
        nz = int(round(float(ext[2]) / VOXEL_RES)) + 1
        self.grid_shape = (nx, ny, nz)
        self.grid = np.zeros(self.grid_shape, dtype=np.uint8)
        self._scale = np.array([nx - 1, ny - 1, nz - 1], dtype=np.float32) / ext
        self._max_idx = np.array([nx - 1, ny - 1, nz - 1], dtype=np.int32)
        self._xs = np.linspace(float(bmin[0]), float(bmax[0]), nx, dtype=np.float32)
        self._ys = np.linspace(float(bmin[1]), float(bmax[1]), ny, dtype=np.float32)
        self._zs = np.linspace(float(bmin[2]), float(bmax[2]), nz, dtype=np.float32)

    def reset(self):
        self.grid.fill(0)

    def update(self, depth_m: np.ndarray, cam_pos_flu: np.ndarray, R_cam_world_flu: np.ndarray):
        """Integrate one planar depth image [H, W] (metres) from camera pose in FLU world."""
        d_sub = np.asarray(depth_m, dtype=np.float32)[::self.pixel_stride, ::self.pixel_stride].reshape(-1)
        valid_hit = np.isfinite(d_sub) & (d_sub >= CAM_MIN_RANGE) & (d_sub < CAM_MAX_RANGE - 1e-3)
        d_clean = np.where(np.isfinite(d_sub) & (d_sub > 0.0), np.minimum(d_sub, CAM_MAX_RANGE), CAM_MAX_RANGE)

        ranges = d_clean * self._ray_norm
        ro = np.asarray(cam_pos_flu, dtype=np.float32)
        rd = self._rays_cam @ np.asarray(R_cam_world_flu, dtype=np.float32).T

        # 1. Mark free space along [0, min(range, 5.0)]
        free_dist = np.minimum(ranges, FREE_MAX_RANGE)
        step_dist = free_dist[:, None] * self._free_t[None, :]
        pts_free = ro[None, None, :] + rd[:, None, :] * step_dist[:, :, None]
        idx_f = ((pts_free - self.box_min) * self._scale).astype(np.int32)
        np.clip(idx_f, 0, self._max_idx, out=idx_f)
        fx_i = idx_f[..., 0].ravel()
        fy_i = idx_f[..., 1].ravel()
        fz_i = idx_f[..., 2].ravel()
        cur = self.grid[fx_i, fy_i, fz_i]
        self.grid[fx_i, fy_i, fz_i] = np.maximum(cur, 1)

        # 2. Mark occupied endpoints
        if self.clamp_no_hit_occupied:
            hit_mask = np.ones_like(valid_hit, dtype=bool)
            hit_ranges = np.where(valid_hit, ranges, 1000.0)
        else:
            hit_mask = valid_hit & (ranges <= CAM_MAX_RANGE)
            hit_ranges = ranges
        if np.any(hit_mask):
            pts_occ = ro[None, :] + rd[hit_mask] * hit_ranges[hit_mask, None]
            idx_o = ((pts_occ - self.box_min) * self._scale).astype(np.int32)
            np.clip(idx_o, 0, self._max_idx, out=idx_o)
            self.grid[idx_o[:, 0], idx_o[:, 1], idx_o[:, 2]] = 2

    def extract_local_grid(self, pos_flu: np.ndarray, R_body_flu: np.ndarray) -> np.ndarray:
        """Return (21, 21, 21) float32 ego-centric local occupancy grid rotated by full body orientation."""
        pos = np.asarray(pos_flu, dtype=np.float32)
        R = np.asarray(R_body_flu, dtype=np.float32)
        p_world = pos[None, :] + self._local_pts @ R.T
        idx = np.rint((p_world - self.box_min) * self._scale).astype(np.int32)
        np.clip(idx, 0, self._max_idx, out=idx)
        local = self.grid[idx[:, 0], idx[:, 1], idx[:, 2]].reshape(LOCAL_SIZE, LOCAL_SIZE, LOCAL_SIZE)
        return local.astype(np.float32)

    def exploration_fraction(
        self,
        bounds_min: Optional[Tuple[float, float, float]] = None,
        bounds_max: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float]:
        """Return (explo_corridor_bounds, explo_full_box) in [0, 1]."""
        known = self.grid > 0
        explo_box = float(known.mean())
        if bounds_min is None or bounds_max is None:
            return explo_box, explo_box
        mx = (self._xs >= bounds_min[0]) & (self._xs <= bounds_max[0])
        my = (self._ys >= bounds_min[1]) & (self._ys <= bounds_max[1])
        mz = (self._zs >= bounds_min[2]) & (self._zs <= bounds_max[2])
        sub = known[np.ix_(mx, my, mz)]
        explo_bounds = float(sub.mean()) if sub.size > 0 else explo_box
        return explo_bounds, explo_box

    def topdown_slice(self, z_flu: float, half_band: float = 0.4) -> np.ndarray:
        """2D top-down projection (X, Y) of occupancy near z_flu: 0=unknown, 1=free, 2=occupied."""
        mz = (self._zs >= z_flu - half_band) & (self._zs <= z_flu + half_band)
        if not np.any(mz):
            iz = int(np.clip(round((z_flu - float(self.box_min[2])) * float(self._scale[2])), 0, self.grid_shape[2] - 1))
            return self.grid[:, :, iz].copy()
        return self.grid[:, :, mz].max(axis=2)


def benchmark_mapper(iters: int = 30, warmup: int = 5) -> dict:
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.5, 8.0, size=(CAM_HEIGHT, CAM_WIDTH)).astype(np.float32)
    pos = np.array([-4.0, 0.0, 0.0], dtype=np.float32)
    R = np.eye(3, dtype=np.float32)
    out = {}
    for name, stride, steps in (("exact_101x32k", 1, 101), ("fast_51x8k", 2, 51)):
        m = OccupancyMapper(pixel_stride=stride, n_free_steps=steps)
        ts_upd, ts_ext = [], []
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            m.update(depth, pos, R)
            t1 = time.perf_counter()
            m.extract_local_grid(pos, R)
            t2 = time.perf_counter()
            if i >= warmup:
                ts_upd.append((t1 - t0) * 1000.0)
                ts_ext.append((t2 - t1) * 1000.0)
        ts_upd.sort()
        ts_ext.sort()
        out[name] = {
            "update_ms": round(ts_upd[len(ts_upd) // 2], 3),
            "extract_ms": round(ts_ext[len(ts_ext) // 2], 3),
            "total_ms": round(ts_upd[len(ts_upd) // 2] + ts_ext[len(ts_ext) // 2], 3),
        }
    return out
