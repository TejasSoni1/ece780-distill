"""Unified policy wrappers for running NTNU's full RL teacher and Eduardo's distilled students in AirSim.

Policies:
  - "teacher"   : Full NTNU Active+Grid+n_t stack (frozen DCE VAE 270x480 + online OccupancyMapper + 3D ResNet + MLP + GRU64)
  - "dagger_r4" : Eduardo's ceiling-env DAgger round-4 student (515k params, 12x16 depth + 12-d state + GRU192)
  - "bc"        : Eduardo's ceiling-env BC baseline student (515k params, same architecture)
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from airsim_ntnu.frames import (
    CAM_MOUNT_FLU,
    build_student_state,
    build_teacher_state_21,
    normalize_depth_m,
    transform_action,
)
from airsim_ntnu.occupancy_map import OccupancyMapper
from teacher.ntnu_teacher import NTNUTeacher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDUARDO_DIR = os.path.join(ROOT, "third_party", "eduardo_distill")
if EDUARDO_DIR not in sys.path:
    sys.path.insert(0, EDUARDO_DIR)

import student as edu_student  # noqa: E402
import student_obs as edu_obs  # noqa: E402

DEFAULT_TEACHER_CKPT = os.path.join(ROOT, "checkpoints", "ntnu", "best_000038464_19693568_reward_542.014.pth")
DEFAULT_VAE_CKPT = os.path.join(ROOT, "checkpoints", "ntnu", "ICRA_vae.pth")
DEFAULT_DAGGER_CKPT = os.path.join(ROOT, "checkpoints", "eduardo", "student_ceiling_dagger_r4.pt")
DEFAULT_BC_CKPT = os.path.join(ROOT, "checkpoints", "eduardo", "student_ceiling_bc.pt")
DEFAULT_DP_CKPT = os.path.join(ROOT, "checkpoints", "finetuned", "student_dp.pt")
DEFAULT_FILM_DP_CKPT = os.path.join(ROOT, "checkpoints", "finetuned", "student_film_dp.pt")
DEFAULT_V2_1CH_CKPT = os.path.join(ROOT, "checkpoints", "finetuned", "student_v2_film1ch.pt")
DEFAULT_V2_3CH_CKPT = os.path.join(ROOT, "checkpoints", "finetuned", "student_v2_film3ch.pt")


# ---------------------------------------------------------------------------- NTNU Frozen DCE/VAE Encoder
class DCEImgEncoder(nn.Module):
    """Exact copy of ros_inference/vae.py:ImgEncoder (ResNet8 depth encoder, 270x480 -> 2*64)."""

    def __init__(self, input_dim: int = 1, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.elu = nn.ELU()
        self.conv0 = nn.Conv2d(input_dim, 32, kernel_size=5, stride=2, padding=2)
        self.conv0_1 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=2)
        self.conv1_0 = nn.Conv2d(32, 32, kernel_size=5, stride=2, padding=1)
        self.conv1_1 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv2_0 = nn.Conv2d(64, 64, kernel_size=5, stride=2, padding=2)
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv3_0 = nn.Conv2d(128, 128, kernel_size=5, stride=2)
        self.conv0_jump_2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv1_jump_3 = nn.Conv2d(64, 128, kernel_size=5, stride=4, padding=(2, 1))
        self.dense0 = nn.Linear(3 * 6 * 128, 512)
        self.dense1 = nn.Linear(512, 2 * latent_dim)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x0_1 = self.elu(self.conv0_1(self.conv0(img)))
        x1_1 = self.elu(self.conv1_1(self.conv1_0(x0_1)) + self.conv0_jump_2(x0_1))
        x2_1 = self.elu(self.conv2_1(self.conv2_0(x1_1)) + self.conv1_jump_3(x1_1))
        x = self.conv3_0(x2_1).reshape(img.shape[0], -1)
        z = self.dense1(self.elu(self.dense0(x)))
        mean = z[:, : self.latent_dim]
        logvar = z[:, self.latent_dim :]
        return mean, logvar


class DCEWrapper(nn.Module):
    """Frozen DCE encoder matching ros_inference/vae_image_encoder.py."""

    def __init__(self, ckpt_path: str = DEFAULT_VAE_CKPT, device: str = "cpu", sample_latent: bool = False):
        super().__init__()
        self.device = torch.device(device)
        self.sample_latent = sample_latent
        self.encoder = DCEImgEncoder(input_dim=1, latent_dim=64)
        try:
            raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            raw = torch.load(ckpt_path, map_location="cpu")
        enc_sd = {}
        for k, v in raw.items():
            k2 = k.replace("module.", "").replace("dronet.", "encoder.")
            if k2.startswith("encoder."):
                enc_sd[k2[len("encoder.") :]] = v
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.encoder.to(self.device).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, depth_norm: np.ndarray) -> torch.Tensor:
        """depth_norm: [H, W] float32 in {-1} U [0.02, 1.0]. Returns (1, 64) latent."""
        t = torch.from_numpy(depth_norm).to(self.device).float().unsqueeze(0).unsqueeze(0)
        if t.shape[-2:] != (270, 480):
            t = F.interpolate(t, (270, 480), mode="nearest")
        mean, logvar = self.encoder(t)
        if self.sample_latent:
            std = torch.exp(0.5 * logvar)
            return mean + torch.randn_like(std) * std
        return mean


# ---------------------------------------------------------------------------- Unified Agent Interface
class BaseAgent:
    name: str
    display_name: str
    color_bgr: Tuple[int, int, int]

    def reset(self):
        raise NotImplementedError

    def step(
        self,
        depth_m: np.ndarray,
        pos_flu: np.ndarray,
        R_body_flu: np.ndarray,
        vel_world_flu: np.ndarray,
        ang_vel_body_flu: np.ndarray,
        goal_flu: np.ndarray,
        cam_pitch: float,
        cam_yaw: float,
        R_cam_local_flu: np.ndarray,
        prev_action_phys: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Return (action_raw_clamped (6,), action_phys (6,), extras dict)."""
        raise NotImplementedError


class NTNUTeacherAgent(BaseAgent):
    """Full NTNU Active+Grid+n_t RL teacher with online occupancy mapping & frozen DCE."""

    name = "teacher"
    display_name = "NTNU RL Teacher (Active+Grid+n_t, 2.40M)"
    color_bgr = (255, 165, 40)  # vivid blue-cyan in BGR

    def __init__(
        self,
        ckpt_path: str = DEFAULT_TEACHER_CKPT,
        vae_path: str = DEFAULT_VAE_CKPT,
        device: str = "cpu",
        deterministic: bool = True,
        sample_dce: bool = False,
        mapper_stride: int = 2,
        mapper_steps: int = 51,
        median_filter: bool = False,
        passive_cam: bool = False,
    ):
        self.device = torch.device(device)
        self.deterministic = deterministic
        self.median_filter = bool(median_filter)
        self.passive_cam = bool(passive_cam)
        self.teacher = NTNUTeacher.from_checkpoint(ckpt_path, map_location=self.device)
        self.dce = DCEWrapper(vae_path, device=device, sample_latent=sample_dce)
        self.mapper = OccupancyMapper(pixel_stride=mapper_stride, n_free_steps=mapper_steps)
        self.h = self.teacher.init_state(1, self.device)
        self.last_local_grid: Optional[np.ndarray] = None
        self.cam_mount_flu = CAM_MOUNT_FLU.copy()

    def reset(self):
        self.h = self.teacher.init_state(1, self.device)
        self.mapper.reset()
        self.last_local_grid = None

    @torch.no_grad()
    def step(
        self,
        depth_m: np.ndarray,
        pos_flu: np.ndarray,
        R_body_flu: np.ndarray,
        vel_world_flu: np.ndarray,
        ang_vel_body_flu: np.ndarray,
        goal_flu: np.ndarray,
        cam_pitch: float,
        cam_yaw: float,
        R_cam_local_flu: np.ndarray,
        prev_action_phys: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        t0 = time.perf_counter()
        d_in = depth_m
        if self.median_filter:
            import cv2
            d_clean = np.where(np.isfinite(d_in) & (d_in >= 0.2), np.minimum(d_in, 10.0), 10.0).astype(np.float32)
            d_in = cv2.medianBlur(d_clean, 3)
        # 1. Update online occupancy map from current depth + camera pose
        cam_pos_flu = pos_flu + R_body_flu @ self.cam_mount_flu
        R_cam_world_flu = R_body_flu @ R_cam_local_flu
        self.mapper.update(d_in, cam_pos_flu, R_cam_world_flu)
        local_grid = self.mapper.extract_local_grid(pos_flu, R_body_flu)
        self.last_local_grid = local_grid
        t_map = (time.perf_counter() - t0) * 1000.0

        # 2. Frozen DCE depth encoding
        t1 = time.perf_counter()
        depth_norm = normalize_depth_m(d_in)
        dce_z = self.dce.encode(depth_norm)  # (1, 64)
        t_dce = (time.perf_counter() - t1) * 1000.0

        # 3. Policy forward pass
        t2 = time.perf_counter()
        state21 = build_teacher_state_21(
            pos_flu, R_body_flu, vel_world_flu, ang_vel_body_flu, goal_flu, prev_action_phys, cam_pitch, cam_yaw
        )
        obs85 = torch.cat([torch.from_numpy(state21).to(self.device).unsqueeze(0), dce_z], dim=1)
        grid_t = torch.from_numpy(local_grid).to(self.device).unsqueeze(0).unsqueeze(0)
        mean, log_std, self.h = self.teacher(obs85, grid_t, self.h)
        if self.deterministic:
            raw = mean[0].cpu().numpy()
        else:
            std = log_std.exp().clamp(1e-4, 1e4)
            raw = (mean + std * torch.randn_like(std))[0].cpu().numpy()
        t_pol = (time.perf_counter() - t2) * 1000.0

        a_clamped = np.clip(raw, -1.0, 1.0)
        if self.passive_cam:
            a_clamped[4:6] = 0.0
        a_phys = transform_action(a_clamped)
        return a_clamped, a_phys, {
            "depth_norm": depth_norm,
            "local_grid": local_grid,
            "timing_ms": {"map": t_map, "dce": t_dce, "policy": t_pol, "total": t_map + t_dce + t_pol},
        }


class EduardoStudentAgent(BaseAgent):
    """Eduardo's DiffPhysDrone-style distilled student (515k params, 12x16 depth + 12-d state + GRU192, NO grid).

    Optional ablation modes (zero retraining):
      - zero_gru=True  : resets GRU hidden state before every step (tests temporal memory contribution)
      - action_ema<1.0 : exponential moving average on normalized actions (tests oscillation damping)
    """

    def __init__(
        self,
        name: str,
        display_name: str,
        ckpt_path: str,
        color_bgr: Tuple[int, int, int],
        device: str = "cpu",
        zero_gru: bool = False,
        action_ema: float = 1.0,
        median_filter: bool = False,
        passive_cam: bool = False,
        brake_dist_m: float = 0.0,
    ):
        self.name = name
        self.display_name = display_name
        self.color_bgr = color_bgr
        self.device = torch.device(device)
        self.zero_gru = bool(zero_gru)
        self.action_ema = float(action_ema)
        self.median_filter = bool(median_filter)
        self.passive_cam = bool(passive_cam)
        self.brake_dist_m = float(brake_dist_m)
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd = ck["model"] if "model" in ck else ck
        self.in_ch = int(ck.get("in_ch", sd["conv.0.weight"].shape[1]))
        if ck.get("use_film", False) or "cam_film.weight" in sd or self.in_ch > 1:
            from diffphys_finetune.film_student import load_finetuned_student
            self.policy = load_finetuned_student(ckpt_path, num_envs=1, device=device)
        else:
            self.policy = edu_student.load_student(ckpt_path, num_envs=1, device=device)
        self._ema_state: Optional[np.ndarray] = None
        self._prev_ch0: Optional[torch.Tensor] = None

    def reset(self):
        self.policy.reset()
        self._ema_state = None
        self._prev_ch0 = None

    @torch.no_grad()
    def step(
        self,
        depth_m: np.ndarray,
        pos_flu: np.ndarray,
        R_body_flu: np.ndarray,
        vel_world_flu: np.ndarray,
        ang_vel_body_flu: np.ndarray,
        goal_flu: np.ndarray,
        cam_pitch: float,
        cam_yaw: float,
        R_cam_local_flu: np.ndarray,
        prev_action_phys: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        t0 = time.perf_counter()
        if self.zero_gru:
            self.policy.reset()
        d_in = depth_m
        if self.median_filter:
            import cv2
            # 3x3 median filter strips single-pixel stereo holes & specular outliers (~0.1 ms CPU) while preserving obstacles
            d_clean = np.where(np.isfinite(d_in) & (d_in >= 0.2), np.minimum(d_in, 10.0), 10.0).astype(np.float32)
            d_in = cv2.medianBlur(d_clean, 3)
        depth_norm = normalize_depth_m(d_in)
        if self.in_ch == 3:
            from diffphys_finetune.film_student import depth_to_3ch_student
            dn_t = torch.from_numpy(depth_norm)[None, None].to(self.device)
            D = torch.where(dn_t < 0, torch.full_like(dn_t, 0.3), dn_t * 10.0).clamp(0.3, 10.0)
            y_hi = (10.0 - D) / (10.0 - 0.3)
            depth_in, ch0 = depth_to_3ch_student(y_hi, self._prev_ch0)
            self._prev_ch0 = ch0
            depth_vis = ch0[0, 0].cpu().numpy()
        else:
            depth_in = edu_obs.depth_to_student(torch.from_numpy(depth_norm)[None, None]).to(self.device)
            depth_vis = depth_in[0, 0].cpu().numpy()
        state12 = build_student_state(pos_flu, R_body_flu, vel_world_flu, goal_flu, cam_pitch, cam_yaw)
        state_t = torch.from_numpy(state12).to(self.device).unsqueeze(0)
        a_norm = self.policy.act(depth_in, state_t)[0].cpu().numpy()
        if self.action_ema < 1.0:
            if self._ema_state is None:
                self._ema_state = a_norm.copy()
            else:
                self._ema_state = self.action_ema * a_norm + (1.0 - self.action_ema) * self._ema_state
            a_norm = self._ema_state.copy()
        if self.passive_cam:
            a_norm[4:6] = 0.0
        if self.brake_dist_m > 0.0:
            # Clearance-adaptive speed scaling: slow smoothly down to 0.45x when central depth < brake_dist_m
            H, W = d_in.shape
            center = d_in[H // 4 : 3 * H // 4, W // 4 : 3 * W // 4]
            valid_c = center[np.isfinite(center) & (center >= 0.2)]
            if valid_c.size > 0:
                d_p10 = float(np.percentile(valid_c, 10))
                if d_p10 < self.brake_dist_m:
                    scale = 0.45 + 0.55 * max(0.0, (d_p10 - 0.5) / max(0.2, self.brake_dist_m - 0.5))
                    a_norm[0:3] *= scale
        t_tot = (time.perf_counter() - t0) * 1000.0
        a_phys = transform_action(a_norm)
        return a_norm, a_phys, {
            "depth_norm": depth_norm,
            "student_depth": depth_vis,
            "timing_ms": {"map": 0.0, "dce": 0.0, "policy": t_tot, "total": t_tot},
        }


def make_agent(key: str, device: str = "cpu", **kwargs) -> BaseAgent:
    if key == "teacher":
        return NTNUTeacherAgent(device=device, **kwargs)
    if key == "teacher_med":
        ag = NTNUTeacherAgent(device=device, median_filter=True, **kwargs)
        ag.name = "teacher_med"
        ag.display_name = "NTNU RL Teacher + 3x3 Median (2.40M)"
        return ag
    if key == "teacher_passive":
        ag = NTNUTeacherAgent(device=device, passive_cam=True, **kwargs)
        ag.name = "teacher_passive"
        ag.display_name = "Ablation: Teacher Fixed Camera (0,0)"
        return ag
    if key == "dagger_r4_passive":
        return EduardoStudentAgent(
            name="dagger_r4_passive",
            display_name="Ablation: DAgger-r4 Fixed Camera (0,0)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DAGGER_CKPT),
            color_bgr=(120, 180, 120),
            device=device,
            passive_cam=True,
        )
    if key == "student_film_dp_passive":
        return EduardoStudentAgent(
            name="student_film_dp_passive",
            display_name="Ablation: FiLM+DP Fixed Camera (0,0)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_FILM_DP_CKPT),
            color_bgr=(100, 190, 160),
            device=device,
            passive_cam=True,
        )
    if key == "student_dp_brake":
        return EduardoStudentAgent(
            name="student_dp_brake",
            display_name="DiffPhys + Adaptive Brake (515k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DP_CKPT),
            color_bgr=(255, 220, 80),
            device=device,
            median_filter=True,
            brake_dist_m=2.0,
        )
    if key == "student_film_dp_brake":
        return EduardoStudentAgent(
            name="student_film_dp_brake",
            display_name="FiLM+DP + Adaptive Brake (516k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_FILM_DP_CKPT),
            color_bgr=(90, 255, 190),
            device=device,
            median_filter=True,
            brake_dist_m=2.0,
        )
    if key == "dagger_r4":
        return EduardoStudentAgent(
            name="dagger_r4",
            display_name="Distilled Student DAgger-r4 (515k, no-grid)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DAGGER_CKPT),
            color_bgr=(70, 220, 90),
            device=device,
        )
    if key == "dagger_r4_med":
        return EduardoStudentAgent(
            name="dagger_r4_med",
            display_name="DAgger-r4 + 3x3 Median (515k, no-grid)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DAGGER_CKPT),
            color_bgr=(110, 235, 130),
            device=device,
            median_filter=True,
        )
    if key == "dagger_r4_nogru":
        return EduardoStudentAgent(
            name="dagger_r4_nogru",
            display_name="Ablation: DAgger-r4 Memoryless (h=0)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DAGGER_CKPT),
            color_bgr=(190, 95, 225),
            device=device,
            zero_gru=True,
        )
    if key == "dagger_r4_ema":
        return EduardoStudentAgent(
            name="dagger_r4_ema",
            display_name="Ablation: DAgger-r4 + Action EMA (0.5)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DAGGER_CKPT),
            color_bgr=(180, 230, 60),
            device=device,
            action_ema=0.5,
        )
    if key == "bc":
        return EduardoStudentAgent(
            name="bc",
            display_name="Distilled Student BC (515k, no-grid)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_BC_CKPT),
            color_bgr=(50, 145, 255),
            device=device,
        )
    if key == "student_dp":
        return EduardoStudentAgent(
            name="student_dp",
            display_name="DiffPhys-Finetuned Student (515k, no-grid)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DP_CKPT),
            color_bgr=(240, 210, 45),
            device=device,
        )
    if key == "student_dp_robust":
        return EduardoStudentAgent(
            name="student_dp_robust",
            display_name="DiffPhys Student + 3x3 Median (515k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_DP_CKPT),
            color_bgr=(245, 225, 95),
            device=device,
            median_filter=True,
        )
    if key == "student_film_dp":
        return EduardoStudentAgent(
            name="student_film_dp",
            display_name="FiLM + DiffPhys Student (516k, no-grid)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_FILM_DP_CKPT),
            color_bgr=(80, 240, 180),
            device=device,
        )
    if key == "student_film_dp_robust":
        return EduardoStudentAgent(
            name="student_film_dp_robust",
            display_name="FiLM + DiffPhys + 3x3 Median (516k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_FILM_DP_CKPT),
            color_bgr=(120, 255, 220),
            device=device,
            median_filter=True,
        )
    if key == "student_v2_film1ch":
        return EduardoStudentAgent(
            name="student_v2_film1ch",
            display_name="v2 FiLM-1ch + DiffPhys + Med (516k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_V2_1CH_CKPT),
            color_bgr=(70, 220, 255),
            device=device,
            median_filter=True,
        )
    if key == "student_v2_film1ch_nogru":
        return EduardoStudentAgent(
            name="student_v2_film1ch_nogru",
            display_name="Ablation: FiLM+DP v2 Memoryless (h=0)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_V2_1CH_CKPT),
            color_bgr=(190, 95, 225),
            device=device,
            median_filter=True,
            zero_gru=True,
        )
    if key == "student_v2_film1ch_passive":
        return EduardoStudentAgent(
            name="student_v2_film1ch_passive",
            display_name="Ablation: FiLM+DP v2 Locked Gimbal (0 deg)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_V2_1CH_CKPT),
            color_bgr=(220, 120, 90),
            device=device,
            median_filter=True,
            passive_cam=True,
        )
    if key == "student_v2_film1ch_raw":
        return EduardoStudentAgent(
            name="student_v2_film1ch_raw",
            display_name="Ablation: FiLM+DP v2 No Median Filter",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_V2_1CH_CKPT),
            color_bgr=(150, 150, 150),
            device=device,
            median_filter=False,
        )
    if key == "student_v2_film3ch":
        return EduardoStudentAgent(
            name="student_v2_film3ch",
            display_name="v2 FiLM-3ch [Max+Avg+dMax] + Med (516k)",
            ckpt_path=kwargs.get("ckpt_path", DEFAULT_V2_3CH_CKPT),
            color_bgr=(140, 255, 110),
            device=device,
            median_filter=True,
        )
    raise ValueError(f"Unknown policy key: {key!r}")
