"""Sim-agnostic evaluation harness: run exactly N complete episodes of a policy in a vector env
(distill/interface.py contract) and report success / crash / timeout rates with Wilson 95% CIs.

Only episodes that START after the harness begins are counted (the env's initial episodes all start at reset, so
they count; with auto-reset this keeps every counted episode a full, unbiased episode). Once N episodes have been
counted, further completions are ignored.
"""
from __future__ import annotations

import math
from typing import Callable, Dict

import torch

from distill.interface import teacher_inputs, unpack_obs


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)


class TeacherPolicy:
    def __init__(self, teacher, deterministic=True):
        self.t, self.det = teacher, deterministic

    def init_state(self, n, device):
        return self.t.init_state(n, device)

    def __call__(self, obs, h):
        mean, log_std, h = self.t(*teacher_inputs(obs), h)
        if not self.det:
            mean = mean + log_std.exp().clamp(1e-4, 1e4) * torch.randn_like(mean)
        return mean, h


class StudentPolicy:
    def __init__(self, student):
        self.s = student.eval()

    def init_state(self, n, device):
        return self.s.init_state(n, device)

    @torch.no_grad()
    def __call__(self, obs, h):
        return self.s(obs, h)


@torch.no_grad()
def run_episodes(env, policy, n_episodes: int, device, max_steps: int = 10_000_000,
                 on_episode: Callable[[Dict], None] = None) -> Dict:
    n = env.num_envs
    obs = env.reset()
    h = policy.init_state(n, device)
    ep_len = torch.zeros(n, dtype=torch.long)
    counts = {"success": 0, "crash": 0, "timeout": 0}
    explo, lens = [], []
    done_eps = 0
    for _ in range(max_steps):
        a, h = policy(unpack_obs(obs, device), h)
        obs, term, trunc, info = env.step(a)
        ep_len += 1
        done = (term | trunc).cpu()
        for i in done.nonzero(as_tuple=False).flatten().tolist():
            if done_eps >= n_episodes:
                break
            outcome = "success" if bool(info["successes"][i]) else "crash" if bool(info["crashes"][i]) else "timeout"
            counts[outcome] += 1
            lens.append(int(ep_len[i]))
            if "exploration" in info:
                explo.append(float(info["exploration"][i]))
            if on_episode:
                on_episode({"env": i, "outcome": outcome, "len": int(ep_len[i]),
                            "exploration": explo[-1] if "exploration" in info else None})
            done_eps += 1
        ep_len[done] = 0
        h = torch.where(done.to(h.device)[:, None], torch.zeros_like(h), h)
        if done_eps >= n_episodes:
            break
    res = {"episodes": done_eps}
    for k, v in counts.items():
        p, lo, hi = wilson(v, done_eps)
        res[k] = p
        res[k + "_ci95"] = (lo, hi)
    res["mean_len"] = sum(lens) / max(1, len(lens))
    if explo:
        res["exploration_mean"] = sum(explo) / len(explo)
    return res
