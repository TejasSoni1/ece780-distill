"""Student policies for distilling the NTNU active-perception teacher (sim-agnostic).

Every student maps a dict of observations + recurrent state to the teacher's 6-d raw action mean:
    forward(obs: Dict[str, Tensor], h: Tensor) -> (action (N,6), h_new)
Observation keys (see distill/interface.py):
    "state" (N,21)        teacher obs[0:21]: goal dir+dist, roll/pitch, 0, lin/ang vel, prev action, camera angles
    "dce"   (N,64)        DCE latent (teacher obs[21:85])
    "grid"  (N,1,21,21,21) raw occupancy {0 unknown, 1 free, 2 occupied}
    "depth" (N,1,H,W)     depth normalised by 10 m: [0,1], -1 = closer than min range

Families (all built from a config dict via `build_student`):
    teacher_arch   : same inputs + architecture as the teacher, trained from scratch (Stage B exit check)
    grid_mlp       : DCE + grid (3D ResNet, width-scaled) + MLP + GRU         (H1: grid kept, smaller)
    nogrid_dce     : DCE + state + MLP + GRU(H)                               (H2: grid removed, frozen DCE)
    nogrid_cnn     : DiffPhys-style CNN on low-res inverted depth + state, fused by addition -> GRU (H2/H3)
                     width=1.0, res=(16,12)-equivalent is the "DiffPhys-sized" smallest reference student.

Compatible with Python 3.8 / torch 1.13 and Python 3.11 / torch 2.x.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

STATE_DIM = 21
DCE_DIM = 64
ACT_DIM = 6
GRID = 21
DEPTH_MAX_M = 10.0
DEPTH_MIN_M = 0.2


# ----------------------------------------------------------------------------------------------- utils
class InputNorm(nn.Module):
    """Fixed (non-learned) per-feature standardisation. Call `fit(x)` once on teacher data, then it is frozen."""

    def __init__(self, shape, clip: float = 5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("std", torch.ones(shape))
        self.register_buffer("fitted", torch.zeros(()))
        self.clip = clip

    @torch.no_grad()
    def fit(self, x: Tensor):
        x = x.float().reshape(-1, *self.mean.shape)
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp_min(1e-2))
        self.fitted.fill_(1.0)

    def forward(self, x: Tensor) -> Tensor:
        return ((x.float() - self.mean) / self.std).clamp(-self.clip, self.clip)


def preprocess_depth(depth: Tensor, out_hw: Tuple[int, int]) -> Tensor:
    """Normalised depth (N,1,H,W) -> inverted depth max-pooled to out_hw (DiffPhys convention:
    inverse depth so near obstacles are large; max-pool keeps the nearest return per cell)."""
    d_m = depth * DEPTH_MAX_M
    d_m = torch.where(depth < 0, torch.full_like(d_m, DEPTH_MIN_M), d_m)  # closer than min range -> min range
    x = 1.0 / d_m.clamp(DEPTH_MIN_M, DEPTH_MAX_M)                          # in [0.1, 5]
    x = F.adaptive_max_pool2d(x, out_hw)
    return x - 0.6  # rough centring, as in DiffPhys (3/d - 0.6)


class ResBlock3D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.core = nn.Sequential(nn.ELU(), nn.Conv3d(ch, ch, 3, 1, 1), nn.ELU(), nn.Conv3d(ch, ch, 3, 1, 1))

    def forward(self, x):
        return x + self.core(x)


class GridEncoder3D(nn.Module):
    """Teacher's IMPALA-style 3D ResNet with a width multiplier and configurable depth."""

    def __init__(self, width: float = 1.0, stages: Sequence[Tuple[int, int]] = ((8, 2), (16, 2), (16, 2))):
        super().__init__()
        layers = []
        c = 1
        for out_ch, n_blocks in stages:
            oc = max(1, int(round(out_ch * width)))
            layers += [nn.Conv3d(c, oc, 3, 1, 1), nn.MaxPool3d(3, 2, 1)]
            layers += [ResBlock3D(oc) for _ in range(n_blocks)]
            c = oc
        layers.append(nn.ELU())
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.out_dim = self.net(torch.zeros(1, 1, GRID, GRID, GRID)).numel()

    def forward(self, g):
        return self.net(g).flatten(1)


class DepthCNN(nn.Module):
    """DiffPhysDrone stem: Conv(k2,s2) -> Conv(k3) -> Conv(k3) (LeakyReLU 0.05) -> flatten -> Linear(feat)."""

    def __init__(self, in_hw: Tuple[int, int], channels=(32, 64, 128), feat: int = 192):
        super().__init__()
        c1, c2, c3 = channels
        self.in_hw = tuple(in_hw)
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, 2, 2, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(c1, c2, 3, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(c2, c3, 3, bias=False), nn.LeakyReLU(0.05),
            nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, 1, *self.in_hw)).shape[1]
        self.proj = nn.Linear(n, feat, bias=False)

    def forward(self, x):
        return self.proj(self.conv(x))


# --------------------------------------------------------------------------------------------- students
class StudentBase(nn.Module):
    rnn_size: int
    uses = ()  # observation keys this student consumes

    def init_state(self, n: int, device=None) -> Tensor:
        dev = device if device is not None else next(self.parameters()).device
        return torch.zeros(n, self.rnn_size, device=dev)

    def fit_input_norms(self, obs: Dict[str, Tensor]):
        for k, mod in self.norms.items():
            mod.fit(obs[k])


class MLPGRUStudent(StudentBase):
    """Covers teacher_arch / grid_mlp / nogrid_dce: cat[norm(state), norm(dce), grid_feat] -> MLP -> GRU -> head."""

    def __init__(self, use_grid: bool, use_dce: bool, mlp=(256, 128, 64), rnn_size: int = 64,
                 grid_width: float = 1.0, grid_stages=((8, 2), (16, 2), (16, 2))):
        super().__init__()
        self.use_grid, self.use_dce, self.rnn_size = use_grid, use_dce, rnn_size
        self.uses = ("state",) + (("dce",) if use_dce else ()) + (("grid",) if use_grid else ())
        self.norms = nn.ModuleDict({"state": InputNorm((STATE_DIM,))})
        d = STATE_DIM
        if use_dce:
            self.norms["dce"] = InputNorm((DCE_DIM,))
            d += DCE_DIM
        if use_grid:
            self.norms["grid"] = InputNorm((1, GRID, GRID, GRID))
            self.grid_enc = GridEncoder3D(grid_width, grid_stages)
            d += self.grid_enc.out_dim
        layers = []
        for w in mlp:
            layers += [nn.Linear(d, w), nn.ELU()]
            d = w
        self.mlp = nn.Sequential(*layers)
        self.gru = nn.GRUCell(d, rnn_size)
        self.head = nn.Linear(rnn_size, ACT_DIM)

    def forward(self, obs: Dict[str, Tensor], h: Tensor) -> Tuple[Tensor, Tensor]:
        xs = [self.norms["state"](obs["state"])]
        if self.use_dce:
            xs.append(self.norms["dce"](obs["dce"]))
        if self.use_grid:
            g = obs["grid"].float()
            if g.dim() == 4:
                g = g.unsqueeze(1)
            xs.append(self.grid_enc(self.norms["grid"](g)))
        h = self.gru(self.mlp(torch.cat(xs, 1)), h)
        return self.head(h), h


class DiffPhysStudent(StudentBase):
    """DiffPhysDrone-style: depth CNN feature + Linear(state) fused by addition -> LeakyReLU -> GRUCell -> FC."""

    def __init__(self, depth_hw=(12, 16), width: float = 1.0, feat: int = 192, use_dce: bool = False):
        super().__init__()
        ch = tuple(max(4, int(round(c * width))) for c in (32, 64, 128))
        feat = max(16, int(round(feat * width)))
        self.depth_hw, self.rnn_size, self.use_dce = tuple(depth_hw), feat, use_dce
        self.uses = ("state", "depth") + (("dce",) if use_dce else ())
        self.norms = nn.ModuleDict({"state": InputNorm((STATE_DIM,))})
        d_state = STATE_DIM
        if use_dce:
            self.norms["dce"] = InputNorm((DCE_DIM,))
            d_state += DCE_DIM
        self.stem = DepthCNN(self.depth_hw, ch, feat)
        self.v_proj = nn.Linear(d_state, feat)
        self.act = nn.LeakyReLU(0.05)
        self.gru = nn.GRUCell(feat, feat)
        self.fc = nn.Linear(feat, ACT_DIM)

    def forward(self, obs: Dict[str, Tensor], h: Tensor) -> Tuple[Tensor, Tensor]:
        x = preprocess_depth(obs["depth"], self.depth_hw)
        s = [self.norms["state"](obs["state"])]
        if self.use_dce:
            s.append(self.norms["dce"](obs["dce"]))
        z = self.act(self.stem(x) + self.v_proj(torch.cat(s, 1)))
        h = self.gru(z, h)
        return self.fc(self.act(h)), h


def build_student(cfg: dict) -> StudentBase:
    fam = cfg["family"]
    if fam == "teacher_arch":
        return MLPGRUStudent(use_grid=True, use_dce=True)
    if fam == "grid_mlp":
        return MLPGRUStudent(use_grid=True, use_dce=cfg.get("use_dce", True), mlp=tuple(cfg.get("mlp", (256, 128, 64))),
                             rnn_size=cfg.get("rnn_size", 64), grid_width=cfg.get("grid_width", 1.0))
    if fam == "nogrid_dce":
        return MLPGRUStudent(use_grid=False, use_dce=True, mlp=tuple(cfg.get("mlp", (256, 128, 64))),
                             rnn_size=cfg.get("rnn_size", 64))
    if fam == "nogrid_cnn":
        return DiffPhysStudent(depth_hw=tuple(cfg.get("depth_hw", (12, 16))), width=cfg.get("width", 1.0),
                               use_dce=cfg.get("use_dce", False))
    raise ValueError(f"unknown student family {fam}")


# ------------------------------------------------------------------------------------- cost accounting
def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def count_macs(model: StudentBase, obs: Dict[str, Tensor]) -> int:
    """Multiply-accumulates for one batch-1 step (Conv/Linear/GRU), via forward hooks."""
    macs = [0]

    def conv_hook(m, inp, out):
        k = m.weight[0].numel()  # in_ch/groups * prod(kernel)
        macs[0] += out.numel() // out.shape[0] * k

    def lin_hook(m, inp, out):
        macs[0] += m.in_features * m.out_features

    def gru_hook(m, inp, out):
        macs[0] += 3 * (m.input_size * m.hidden_size + m.hidden_size * m.hidden_size)

    hooks = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Conv3d)):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, (nn.GRUCell, nn.GRU)):
            hooks.append(mod.register_forward_hook(gru_hook))
    one = {k: v[:1] for k, v in obs.items()}
    with torch.no_grad():
        model(one, model.init_state(1, one["state"].device))
    for hk in hooks:
        hk.remove()
    return macs[0]


def cpu_latency_ms(model: StudentBase, obs: Dict[str, Tensor], iters: int = 200, warmup: int = 20) -> float:
    """Single-thread, batch-1, CPU latency of one recurrent step (warm-up excluded). Median in ms."""
    import time
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    model = model.cpu().eval()
    one = {k: v[:1].cpu() for k, v in obs.items()}
    h = model.init_state(1, torch.device("cpu"))
    ts = []
    with torch.no_grad():
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            _, h = model(one, h)
            if i >= warmup:
                ts.append(time.perf_counter() - t0)
    torch.set_num_threads(prev)
    ts.sort()
    return 1000.0 * ts[len(ts) // 2]
