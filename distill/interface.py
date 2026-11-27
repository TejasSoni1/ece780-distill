"""Sim-agnostic interface between DAgger code and an environment (Aerial Gym adapter or the mock env).

An env is a batched, auto-resetting vector env:

    env.num_envs : int
    env.reset() -> obs: Dict[str, Tensor]
    env.step(action_raw (N,6)) -> (obs, terminated (N,) bool, truncated (N,) bool, info: dict)

`action_raw` is in the teacher's raw policy space (pre-clamp); the env applies the Aerial Gym action transform.
Finished envs are reset inside step() and the returned obs is the FIRST obs of the new episode (Aerial Gym
semantics, return_state_before_reset=False). info must contain per-env bool tensors "successes", "crashes",
"timeouts" (meaningful where terminated|truncated) and may contain "exploration" (float, pre-reset value).

Observation dict (all tensors on the env's device, batch-first):
    "state": (N,21) float  = teacher obs[0:21]
    "dce":   (N,64) float  = teacher obs[21:85] (DCE latent as fed to the teacher)
    "grid":  (N,1,21,21,21) raw occupancy {0,1,2} (float or uint8)
    "depth": (N,1,H,W) float, depth / 10 m in [0,1], -1 where closer than min range

Envs may return tensors that they later overwrite in place. Consumers must clone what they keep
(`snapshot_obs` does this and also compresses dtypes for storage).
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor

STATE_DIM = 21
DCE_DIM = 64
OBS_KEYS = ("state", "dce", "grid", "depth")


def teacher_inputs(obs: Dict[str, Tensor]):
    """-> (obs85, grid) exactly as the NTNU teacher expects them."""
    return torch.cat([obs["state"].float(), obs["dce"].float()], 1), obs["grid"]


def snapshot_obs(obs: Dict[str, Tensor], keys=OBS_KEYS, store_device="cpu") -> Dict[str, Tensor]:
    """Clone + compress for storage: grid -> uint8, depth -> float16, rest float32."""
    out = {}
    for k in keys:
        if k not in obs:
            continue
        v = obs[k].detach()
        if k == "grid":
            v = v.to(torch.uint8)
        elif k == "depth":
            v = v.to(torch.float16)
        else:
            v = v.float()
        out[k] = v.to(store_device, copy=True)
    return out


def unpack_obs(obs: Dict[str, Tensor], device) -> Dict[str, Tensor]:
    return {k: v.to(device).float() for k, v in obs.items()}
