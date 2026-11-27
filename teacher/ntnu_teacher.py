"""Plain-PyTorch reimplementation of NTNU's released active-perception policy (Active+Grid[+n_t]).

Loads the sample-factory 2.x checkpoint `state_dict` directly (no sample-factory / Isaac Gym import) so the
teacher can be stepped in shadow mode inside our own DAgger loop, on any machine.

Architecture (verified against the checkpoint tensors and SF 2.1.1 / repo source, see AERIAL_GYM_PLAN.md §1):
    obs(85)  -> RunningMeanStd normalize (eps 1e-5, clip 5)
    grid(1,21,21,21) raw {0,1,2} -> per-voxel RunningMeanStd normalize (clip 5)
    grid -> 3D IMPALA ResNet [(8,2),(16,2),(16,2)] -> ELU -> flatten (432)
    MLP(cat[obs_n, grid_feat]: 517 -> 256 -> 128 -> 64, ELU after every layer)
    GRU(64) single step
    Linear(64 -> 12): means = [:6], log_std = [6:]   (deterministic action = means, raw policy space)

Compatible with Python 3.8 / torch 1.13 (sim box) and Python 3.11 / torch 2.x.
Numerical equivalence with SF must be checked once on the sim box: `python -m teacher.check_against_sf`.
"""
from __future__ import annotations

import codecs
from typing import Dict, Tuple

import torch
from torch import Tensor, nn

OBS_DIM = 85
GRID_SIZE = 21
ACT_DIM = 6
RNN_SIZE = 64
NORM_EPS = 1e-5
NORM_CLIP = 5.0

# observation layout of the 85-d vector (src/task/navigation_active_camera_task.py:process_obs_for_task)
OBS_SLICES = {
    "goal_dir": slice(0, 3),      # unit vector to goal, vehicle (yaw-only) frame
    "goal_dist": slice(3, 4),     # metres
    "roll_pitch": slice(4, 6),    # rad, with U(-0.05,0.05) noise
    "yaw_zero": slice(6, 7),      # always 0
    "lin_vel": slice(7, 10),      # body frame
    "ang_vel": slice(10, 13),     # body frame
    "prev_action": slice(13, 19), # executed (transformed, physical-unit) action
    "cam_angles": slice(19, 21),  # camera pitch, yaw (rad)
    "dce": slice(21, 85),         # DCE/VAE latent (64)
}


class FrozenRunningNorm(nn.Module):
    """Eval-mode equivalent of sample_factory RunningMeanStdInPlace (no statistics updates)."""

    def __init__(self, shape):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("running_var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.ones((1,), dtype=torch.float64))

    def forward(self, x: Tensor) -> Tensor:
        mu = self.running_mean.float()
        sigma = torch.sqrt(self.running_var.float() + NORM_EPS)
        return ((x - mu) / sigma).clamp(-NORM_CLIP, NORM_CLIP)


class ResBlock3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.res_block_core = nn.Sequential(
            nn.ELU(), nn.Conv3d(ch, ch, 3, 1, 1), nn.ELU(), nn.Conv3d(ch, ch, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.res_block_core(x)


def make_resnet3d(in_ch: int = 1, conf=((8, 2), (16, 2), (16, 2))) -> nn.Sequential:
    layers = []
    c = in_ch
    for out_ch, n_blocks in conf:
        layers += [nn.Conv3d(c, out_ch, 3, 1, 1), nn.MaxPool3d(3, 2, 1)]
        layers += [ResBlock3D(out_ch) for _ in range(n_blocks)]
        c = out_ch
    layers.append(nn.ELU())
    return nn.Sequential(*layers)


class NTNUTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_obs = FrozenRunningNorm((OBS_DIM,))
        self.norm_grid = FrozenRunningNorm((1, GRID_SIZE, GRID_SIZE, GRID_SIZE))
        self.conv_head = make_resnet3d(1)
        with torch.no_grad():
            n_grid = self.conv_head(torch.zeros(1, 1, GRID_SIZE, GRID_SIZE, GRID_SIZE)).numel()
        self.grid_feat_dim = n_grid  # 432
        self.mlp = nn.Sequential(
            nn.Linear(OBS_DIM + n_grid, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.gru = nn.GRU(64, RNN_SIZE, 1)
        self.distribution_linear = nn.Linear(RNN_SIZE, 2 * ACT_DIM)
        self.critic_linear = nn.Linear(RNN_SIZE, 1)  # loaded for completeness; unused for labels
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    # ---------------------------------------------------------------- loading
    _KEYMAP = {
        "obs_normalizer.running_mean_std.running_mean_std.observations.": "norm_obs.",
        "obs_normalizer.running_mean_std.running_mean_std.observations_map.": "norm_grid.",
        "encoder.encoders.observations_map.conv_head.": "conv_head.",
        "encoder.mlp_head_custom.": "mlp.",
        "core.core.": "gru.",
        "action_parameterization.distribution_linear.": "distribution_linear.",
        "critic_linear.": "critic_linear.",
    }
    _IGNORED = ("returns_normalizer.",)

    @classmethod
    def from_checkpoint(cls, path: str, map_location="cpu") -> "NTNUTeacher":
        sd = load_sf_checkpoint(path, map_location)["model"]
        model = cls()
        new_sd = {}
        for k, v in sd.items():
            if k.startswith(cls._IGNORED):
                continue
            for src, dst in cls._KEYMAP.items():
                if k.startswith(src):
                    new_sd[dst + k[len(src):]] = v
                    break
            else:
                raise KeyError(f"unmapped checkpoint key {k}")
        model.load_state_dict(new_sd, strict=True)
        return model.to(map_location if isinstance(map_location, (str, torch.device)) else "cpu")

    # ---------------------------------------------------------------- forward
    def init_state(self, n: int, device=None) -> Tensor:
        return torch.zeros(n, RNN_SIZE, device=device or self.distribution_linear.weight.device)

    @torch.no_grad()
    def forward(self, obs: Tensor, grid: Tensor, h: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """obs (N,85) raw; grid (N,1,21,21,21) or (N,21,21,21) raw {0,1,2}; h (N,64).
        Returns (action_mean (N,6) raw policy space, log_std (N,6), h_new (N,64))."""
        if grid.dim() == 4:
            grid = grid.unsqueeze(1)
        o = self.norm_obs(obs.float())
        g = self.norm_grid(grid.float())
        gf = self.conv_head(g).flatten(1)
        z = self.mlp(torch.cat([o, gf], 1))
        out, h_new = self.gru(z.unsqueeze(0), h.unsqueeze(0).contiguous())
        x = out.squeeze(0)
        p = self.distribution_linear(x)
        mean, log_std = p[:, :ACT_DIM], p[:, ACT_DIM:]
        return mean, log_std, h_new.squeeze(0)

    @torch.no_grad()
    def component_forward(self, obs: Tensor, grid: Tensor, h: Tensor) -> Dict[str, Tensor]:
        """Same as forward but returns intermediates (for profiling / debugging)."""
        if grid.dim() == 4:
            grid = grid.unsqueeze(1)
        o = self.norm_obs(obs.float())
        g = self.norm_grid(grid.float())
        gf = self.conv_head(g).flatten(1)
        z = self.mlp(torch.cat([o, gf], 1))
        out, h_new = self.gru(z.unsqueeze(0), h.unsqueeze(0).contiguous())
        return {"obs_norm": o, "grid_norm": g, "grid_feat": gf, "mlp_out": z, "h_new": h_new.squeeze(0)}


def load_sf_checkpoint(path: str, map_location="cpu") -> dict:
    """torch.load with weights_only=True where available, allow-listing the few numpy globals SF pickles
    (checked with pickletools: numpy scalar/dtype + _codecs.encode only)."""
    try:
        import numpy as np
        allow = [np.core.multiarray.scalar, np.dtype, codecs.encode]
        for dt in (np.float64, np.float32, np.int64, np.int32):
            allow.append(type(np.dtype(dt)))
        if hasattr(torch.serialization, "safe_globals"):
            with torch.serialization.safe_globals(allow):
                return torch.load(path, map_location=map_location, weights_only=True)
        # torch < 2.4: weights_only cannot be extended; fall back to a plain load of a trusted, inspected file
        return torch.load(path, map_location=map_location)
    except TypeError:  # very old torch without weights_only kwarg
        return torch.load(path, map_location=map_location)


def teacher_param_breakdown(model: NTNUTeacher) -> Dict[str, int]:
    def n(m):
        return sum(p.numel() for p in m.parameters())
    return {"grid_encoder": n(model.conv_head), "mlp": n(model.mlp), "gru": n(model.gru),
            "action_head": n(model.distribution_linear), "critic": n(model.critic_linear)}
