"""Check NTNUTeacher (plain PyTorch) against sample-factory's actor-critic on the released checkpoint.

Usage (repo root = this project folder; needs sample-factory 2.x and a clone of active-perception-RL-navigation):
    python -m teacher.check_against_sf --ap_repo ~/ece780/ext/active-perception-RL-navigation \
        [--ckpt <path to .pth>] [--device cpu|cuda]

On the sim box (aerial_gym importable) the repo's own CustomEncoder from rl_training/train_aerialgym.py is used.
Elsewhere, a verbatim copy of that class (built on the repo's rl_training/utils/encoder.py) is used instead.
Exit code 0 iff max abs differences of action means, log-stds and GRU states are < tol over a recurrent rollout.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch


def build_sf_actor_critic(ap_repo: str, cfg_json: str, device: str):
    sys.path.insert(0, ap_repo)
    from gymnasium import spaces
    from sample_factory.algo.utils.context import global_model_factory
    from sample_factory.model.actor_critic import create_actor_critic
    from sample_factory.utils.attr_dict import AttrDict

    try:  # real thing (requires isaacgym + aerial_gym import chain)
        from rl_training.train_aerialgym import make_custom_encoder  # noqa: F401
        source = "rl_training.train_aerialgym.CustomEncoder (repo)"
    except Exception as e:  # noqa: BLE001
        from typing import List
        from sample_factory.algo.utils.torch_utils import calc_num_elements
        from sample_factory.model.encoder import Encoder
        from sample_factory.model.model_utils import create_mlp, nonlinearity
        from rl_training.utils.encoder import make_map_encoder

        class CustomEncoder(Encoder):  # verbatim logic of rl_training/train_aerialgym.py:211-242
            def __init__(self, cfg, obs_space):
                super().__init__(cfg)
                out_size = 0
                self.encoders = torch.nn.ModuleDict()
                out_size += obs_space["observations"].shape[0]
                self.encoders["observations_map"] = make_map_encoder(cfg, obs_space["observations_map"], "occupancy")
                out_size += self.encoders["observations_map"].get_out_size()
                obs_space_custom = spaces.Box(np.ones(out_size) * -np.inf, np.ones(out_size) * np.inf)
                mlp_layers: List[int] = cfg.encoder_mlp_layers_custom
                self.mlp_head_custom = create_mlp(mlp_layers, obs_space_custom.shape[0], nonlinearity(cfg))
                if len(mlp_layers) > 0:
                    self.mlp_head_custom = torch.jit.script(self.mlp_head_custom)
                self.encoder_out_size = calc_num_elements(self.mlp_head_custom, obs_space_custom.shape)

            def forward(self, obs_dict):
                x_map_encoding = self.encoders["observations_map"](obs_dict["observations_map"])
                return self.mlp_head_custom(torch.cat((obs_dict["observations"], x_map_encoding), 1))

            def get_out_size(self):
                return self.encoder_out_size

        def make_custom_encoder(cfg, obs_space):
            return CustomEncoder(cfg, obs_space)
        source = f"verbatim copy of CustomEncoder (repo import failed: {type(e).__name__}: {str(e)[:80]})"

    global_model_factory().register_encoder_factory(make_custom_encoder)
    with open(cfg_json) as f:
        cfg = AttrDict(json.load(f))
    cfg.device = "cpu" if device == "cpu" else "gpu"
    obs_space = spaces.Dict({
        "observations": spaces.Box(-np.inf, np.inf, (85,), np.float32),
        "observations_map": spaces.Box(-np.inf, np.inf, (1, 21, 21, 21), np.float32),
    })
    action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
    ac = create_actor_critic(cfg, obs_space, action_space)
    ac.eval()
    ac.model_to_device(torch.device(device))
    return ac, source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ap_repo", default=os.path.expanduser("~/ece780/ext/active-perception-RL-navigation"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()

    net_dir = os.path.join(args.ap_repo, "examples", "pre-trained_network", "default_network")
    ckpt = args.ckpt or sorted(glob.glob(os.path.join(net_dir, "checkpoint_p0", "best_*.pth")))[0]
    from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
    from sample_factory.algo.utils.action_distributions import argmax_actions
    from teacher.ntnu_teacher import NTNUTeacher, load_sf_checkpoint

    ac, source = build_sf_actor_critic(args.ap_repo, os.path.join(net_dir, "config.json"), args.device)
    ac.load_state_dict(load_sf_checkpoint(ckpt, args.device)["model"])
    ours = NTNUTeacher.from_checkpoint(ckpt, args.device)
    print(f"checkpoint: {ckpt}\nSF encoder source: {source}")

    g = torch.Generator().manual_seed(0)
    mu = ours.norm_obs.running_mean.float().cpu()
    sd = ours.norm_obs.running_var.float().sqrt().cpu()
    h_sf = torch.zeros(args.n, 64, device=args.device)
    h_us = torch.zeros(args.n, 64, device=args.device)
    worst = {"mean": 0.0, "log_std": 0.0, "h": 0.0}
    with torch.no_grad():
        for t in range(args.steps):
            obs = (mu + sd * torch.randn(args.n, 85, generator=g)).to(args.device)
            grid = torch.randint(0, 3, (args.n, 1, 21, 21, 21), generator=g).float().to(args.device)
            out = ac(prepare_and_normalize_obs(ac, {"observations": obs.clone(), "observations_map": grid.clone()}), h_sf)
            mean_sf = argmax_actions(ac.action_distribution())
            log_std_sf = out["action_logits"][:, 6:]
            h_sf = out["new_rnn_states"]
            mean_us, log_std_us, h_us = ours(obs, grid, h_us)
            for k, a, b in (("mean", mean_sf, mean_us), ("log_std", log_std_sf, log_std_us), ("h", h_sf, h_us)):
                worst[k] = max(worst[k], (a - b).abs().max().item())
            done = torch.rand(args.n, generator=g) < 0.05
            h_sf[done.to(args.device)] = 0
            h_us[done.to(args.device)] = 0
    print("max abs diff over rollout:", {k: f"{v:.3e}" for k, v in worst.items()})
    print("sample teacher mean action (raw policy space):", mean_us[0].cpu().numpy().round(3))
    ok = all(v < args.tol for v in worst.values())
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
