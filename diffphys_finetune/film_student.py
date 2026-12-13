"""Camera-angle FiLM-conditioned StudentNet (+576 parameters over Eduardo's 515,302-param StudentNet).

Replaces pure additive fusion:
    fused = image_features + state_features
with camera-conditioned FiLM multiplicative gating:
    fused = image_features * (1 + W @ camera_angles + b) + state_features

Initializing W = 0 and b = 0 makes the network mathematically identical to Eduardo's pretrained
StudentNet at step 0, allowing warm-started fine-tuning from student_ceiling_dagger_r4.pt without
losing any distilled skill.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDUARDO_DIR = os.path.join(ROOT, "third_party", "eduardo_distill")
if EDUARDO_DIR not in sys.path:
    sys.path.insert(0, EDUARDO_DIR)

from student import ACT_DIM, HIDDEN, StudentNet, StudentPolicy  # noqa: E402
from student_obs import DEPTH_HW, STATE_DIM  # noqa: E402


class FiLMStudentNet(nn.Module):
    """StudentNet + optional zero-init FiLM camera gating (+576p) and optional 3-ch depth stem (+256p).

    When in_ch == 3, the 3 input channels (all 12x16) are:
      ch0: adaptive_max_pool2d(inv_depth)       [exact original channel, preserves thin rods]
      ch1: adaptive_avg_pool2d(inv_depth)       [preserves narrow flyable gaps vs solid panels]
      ch2: signed max-pool of frame-to-frame Δ  [highlights dynamic moving obstacles]
    Channel 1 & 2 weights in conv[0] and FiLM weights are zero-initialized so step-0 is identical to DAgger-r4.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden: int = HIDDEN,
        act_dim: int = ACT_DIM,
        use_film: bool = True,
        in_ch: int = 1,
    ):
        super().__init__()
        self.use_film = bool(use_film)
        self.in_ch = int(in_ch)
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_ch, 32, 2, 2), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3), nn.LeakyReLU(0.05),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, self.in_ch, *DEPTH_HW)).shape[1]
        self.img_fc = nn.Linear(n_flat, hidden)
        self.state_fc = nn.Linear(state_dim, hidden)
        if self.use_film:
            self.cam_film = nn.Linear(2, hidden)  # 2*192 + 192 = 576 params
            nn.init.zeros_(self.cam_film.weight)
            nn.init.zeros_(self.cam_film.bias)
        self.act = nn.LeakyReLU(0.05)
        self.gru = nn.GRUCell(hidden, hidden)
        self.head = nn.Linear(hidden, act_dim)
        self.hidden = hidden

    def _fuse(self, img_feat: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if self.use_film:
            cam_angles = state[..., 10:12]  # normalized [cam_pitch/(pi/3), cam_yaw/(pi/4)]
            gamma = 1.0 + self.cam_film(cam_angles)
            return self.act(img_feat * gamma + self.state_fc(state))
        return self.act(img_feat + self.state_fc(state))

    def step(self, depth: torch.Tensor, state: torch.Tensor, h: torch.Tensor):
        """One time step: depth [B,in_ch,12,16], state [B,12], h [B,192] -> (action [B,6], h')."""
        img_feat = self.img_fc(self.conv(depth))
        x = self._fuse(img_feat, state)
        h = self.gru(x, h)
        return torch.tanh(self.head(h)), h

    def forward(self, depth_seq: torch.Tensor, state_seq: torch.Tensor, h0: torch.Tensor):
        B, T = state_seq.shape[:2]
        img_feat = self.img_fc(self.conv(depth_seq.reshape(B * T, self.in_ch, *DEPTH_HW))).reshape(B, T, -1)
        x = self._fuse(img_feat, state_seq)
        h, outs = h0, []
        for t in range(T):
            h = self.gru(x[:, t], h)
            outs.append(h)
        return torch.tanh(self.head(torch.stack(outs, 1))), h

    @classmethod
    def from_eduardo_ckpt(
        cls,
        ckpt_path: str,
        use_film: bool = True,
        in_ch: int = 1,
        device: str = "cpu",
    ) -> "FiLMStudentNet":
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd = dict(ck["model"] if "model" in ck else ck)
        net = cls(use_film=use_film, in_ch=in_ch)
        if in_ch > 1 and "conv.0.weight" in sd and sd["conv.0.weight"].shape[1] == 1:
            w0 = sd["conv.0.weight"]
            w_pad = torch.zeros((w0.shape[0], in_ch, w0.shape[2], w0.shape[3]), dtype=w0.dtype, device=w0.device)
            w_pad[:, 0:1] = w0
            sd["conv.0.weight"] = w_pad
        missing, unexpected = net.load_state_dict(sd, strict=False)
        allowed_missing = {"cam_film.weight", "cam_film.bias"} if use_film else set()
        assert set(missing) <= allowed_missing, f"Unexpected missing keys: {missing}"
        assert len(unexpected) == 0, f"Unexpected extra keys: {unexpected}"
        return net.to(device)


def depth_to_3ch_student(inv_depth_hi: torch.Tensor, prev_ch0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Build resolution-invariant [B, 3, 12, 16] tensor from high-res inverted depth y in [0, 1]:
      ch0 = max_pool(y)                   [closest hit, preserves thin rods]
      ch1 = avg_pool(y)                   [cell fill fraction, exposes narrow gaps vs solid panels]
      ch2 = clamp(ch0_t - ch0_{t-1}, -1,1)[temporal depth velocity of closest obstacle, zero sim-to-sim scale mismatch]
    Returns (depth_3ch [B,3,12,16], ch0 [B,1,12,16]).
    """
    ch0 = torch.nn.functional.adaptive_max_pool2d(inv_depth_hi, DEPTH_HW)
    ch1 = torch.nn.functional.adaptive_avg_pool2d(inv_depth_hi, DEPTH_HW)
    if prev_ch0 is None:
        ch2 = torch.zeros_like(ch0)
    else:
        ch2 = (ch0 - prev_ch0).clamp(-1.0, 1.0)
    return torch.cat([ch0, ch1, ch2], dim=1), ch0


def load_finetuned_student(ckpt_path: str, num_envs: int = 1, device: str = "cpu") -> StudentPolicy:
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    sd = ck["model"] if "model" in ck else ck
    use_film = bool(ck.get("use_film", "cam_film.weight" in sd))
    in_ch = int(ck.get("in_ch", sd["conv.0.weight"].shape[1]))
    net = FiLMStudentNet(use_film=use_film, in_ch=in_ch)
    net.load_state_dict(sd, strict=True)
    return StudentPolicy(net, num_envs, device)
