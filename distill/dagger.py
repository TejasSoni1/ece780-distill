"""DAgger for recurrent students with a recurrent (shadow-mode) teacher. Sim-agnostic (see distill/interface.py).

Key correctness rules (each has a unit test in tests/test_dagger.py):
  1. The teacher is stepped on EVERY env step with its own GRU state, regardless of who drives, and its state is
     zeroed exactly at episode starts. Labels = teacher action MEAN in raw policy space.
  2. Who drives is decided per env-episode (prob beta -> teacher), so a student's hidden state is on-policy within
     an episode.
  3. Everything stored is a clone (envs overwrite obs tensors in place).
  4. Training samples fixed-length windows from ONE env's contiguous stream; the student state is zeroed at the
     window start and at every episode start inside the window; the first `burn_in` steps carry no loss.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from distill.interface import snapshot_obs, teacher_inputs, unpack_obs


# ------------------------------------------------------------------------------------------------ buffer
class SequenceBuffer:
    """Aggregated DAgger dataset stored as time-major chunks (T, N, ...) on CPU.
    Each chunk is one collection call; windows are sampled within a single env column of a chunk."""

    def __init__(self, max_steps: int = 2_000_000):
        self.chunks: List[Dict[str, Tensor]] = []
        self.max_steps = max_steps

    def __len__(self):
        return sum(c["label"].shape[0] * c["label"].shape[1] for c in self.chunks)

    def add_chunk(self, chunk: Dict[str, Tensor]):
        self.chunks.append(chunk)
        while len(self) > self.max_steps and len(self.chunks) > 1:
            self.chunks.pop(0)  # FIFO once over capacity (report this if it ever triggers)

    def obs_keys(self):
        return [k for k in self.chunks[0] if k.startswith("obs/")]

    def sample_windows(self, batch: int, length: int, gen: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
        """-> dict of (L, B, ...) tensors incl. 'is_first' (L,B) bool. Chunks weighted by size."""
        sizes = torch.tensor([c["label"].shape[0] * c["label"].shape[1] for c in self.chunks], dtype=torch.float)
        ci = torch.multinomial(sizes, batch, replacement=True, generator=gen)
        out: Dict[str, List[Tensor]] = {}
        for b in range(batch):
            c = self.chunks[int(ci[b])]
            T, N = c["label"].shape[:2]
            L = min(length, T)
            t0 = int(torch.randint(0, T - L + 1, (1,), generator=gen))
            n = int(torch.randint(0, N, (1,), generator=gen))
            for k, v in c.items():
                out.setdefault(k, []).append(v[t0:t0 + L, n])
        return {k: torch.stack(v, 1) for k, v in out.items()}

    def all_obs(self, key: str, max_n: int = 200_000) -> Tensor:
        xs = [c[key].flatten(0, 1) for c in self.chunks]
        x = torch.cat(xs, 0)
        if x.shape[0] > max_n:
            x = x[torch.randperm(x.shape[0])[:max_n]]
        return x

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        for i, c in enumerate(self.chunks):
            torch.save(c, os.path.join(path, f"chunk_{i:05d}.pt"))

    @classmethod
    def load(cls, path: str, max_steps: int = 2_000_000) -> "SequenceBuffer":
        buf = cls(max_steps)
        for f in sorted(os.listdir(path)):
            if f.startswith("chunk_"):
                buf.chunks.append(torch.load(os.path.join(path, f)))
        return buf


# ------------------------------------------------------------------------------------------------ rollout
@dataclass
class EpisodeStats:
    successes: int = 0
    crashes: int = 0
    timeouts: int = 0
    by_driver: Dict[str, List[int]] = field(default_factory=lambda: {"teacher": [0, 0, 0], "student": [0, 0, 0]})

    def total(self):
        return self.successes + self.crashes + self.timeouts

    def as_dict(self):
        d = asdict(self)
        for who, (s, c, t) in self.by_driver.items():
            n = max(1, s + c + t)
            d[f"{who}_success_rate"] = s / n
            d[f"{who}_episodes"] = s + c + t
        return d


class DaggerCollector:
    """Holds the persistent rollout state (env obs, both hidden states, driver mask) across collection calls,
    so episodes continue seamlessly from one DAgger iteration to the next."""

    def __init__(self, env, teacher, student, device, store_keys=("state", "dce", "grid", "depth"), seed: int = 0):
        self.env, self.teacher, self.student, self.device = env, teacher, student, device
        self.store_keys = store_keys
        self.gen = torch.Generator().manual_seed(seed)
        n = env.num_envs
        self.obs = env.reset()
        self.hT = teacher.init_state(n, device)
        self.hS = student.init_state(n, device)
        self.is_first = torch.ones(n, dtype=torch.bool)
        self.teacher_drives = torch.ones(n, dtype=torch.bool)
        self.beta = 1.0

    def _resample_drivers(self, mask: Tensor):
        u = torch.rand(int(mask.sum()), generator=self.gen)
        self.teacher_drives[mask] = u < self.beta

    @torch.no_grad()
    def collect(self, steps: int, beta: float) -> (Dict[str, Tensor], EpisodeStats):
        self.beta = beta
        self.student.eval()
        if self.is_first.all():
            self._resample_drivers(self.is_first)
        n = self.env.num_envs
        rec: Dict[str, List[Tensor]] = {}
        stats = EpisodeStats()
        for _ in range(steps):
            snap = snapshot_obs(self.obs, self.store_keys)
            o = unpack_obs({k: v for k, v in self.obs.items()}, self.device)
            first = self.is_first.to(self.device)
            self.hT = torch.where(first[:, None], torch.zeros_like(self.hT), self.hT)
            self.hS = torch.where(first[:, None], torch.zeros_like(self.hS), self.hS)
            t_obs, t_grid = teacher_inputs(o)
            aT, _, self.hT = self.teacher(t_obs, t_grid, self.hT)
            aS, self.hS = self.student(o, self.hS)
            drive_t = self.teacher_drives.to(self.device)
            a_exec = torch.where(drive_t[:, None], aT, aS)
            for k, v in snap.items():
                rec.setdefault("obs/" + k, []).append(v)
            rec.setdefault("label", []).append(aT.float().cpu())
            rec.setdefault("exec", []).append(a_exec.float().cpu())
            rec.setdefault("is_first", []).append(self.is_first.clone())
            rec.setdefault("teacher_drives", []).append(self.teacher_drives.clone())
            self.obs, term, trunc, info = self.env.step(a_exec)
            done = (term | trunc).cpu()
            if done.any():
                for key, attr, j in (("successes", "successes", 0), ("crashes", "crashes", 1), ("timeouts", "timeouts", 2)):
                    m = info[key].cpu() & done
                    setattr(stats, attr, getattr(stats, attr) + int(m.sum()))
                    stats.by_driver["teacher"][j] += int((m & self.teacher_drives).sum())
                    stats.by_driver["student"][j] += int((m & ~self.teacher_drives).sum())
                self._resample_drivers(done)
            self.is_first = done
        chunk = {k: torch.stack(v, 0) for k, v in rec.items()}
        return chunk, stats


# ------------------------------------------------------------------------------------------------ training
@dataclass
class TrainCfg:
    lr: float = 1e-3
    lr_min: float = 1e-5
    weight_decay: float = 0.0
    batch: int = 64
    window: int = 32
    burn_in: int = 8
    updates: int = 500
    grad_clip: float = 1.0
    act_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def train_on_buffer(student, buf: SequenceBuffer, cfg: TrainCfg, device, gen=None, log: Callable = print) -> Dict[str, float]:
    student.train()
    opt = torch.optim.Adam(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.updates, cfg.lr_min)
    w = torch.tensor(cfg.act_weights, device=device)
    obs_keys = [k for k in buf.obs_keys() if k[4:] in student.uses]
    hist = []
    for u in range(cfg.updates):
        win = buf.sample_windows(cfg.batch, cfg.window, gen)
        L, B = win["label"].shape[:2]
        h = student.init_state(B, device)
        is_first = win["is_first"].to(device)
        label = win["label"].to(device)
        losses = []
        for t in range(L):
            h = torch.where(is_first[t][:, None], torch.zeros_like(h), h)
            o = {k[4:]: win[k][t].to(device).float() for k in obs_keys}
            a, h = student(o, h)
            if t >= cfg.burn_in:
                losses.append(((a - label[t]) ** 2 * w).mean(0))  # per-dim
        per_dim = torch.stack(losses).mean(0)
        loss = per_dim.mean()
        opt.zero_grad()
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        hist.append(per_dim.detach().cpu())
        if (u + 1) % max(1, cfg.updates // 5) == 0:
            pd = torch.stack(hist[-max(1, cfg.updates // 5):]).mean(0)
            log(f"  update {u + 1}/{cfg.updates} loss={pd.mean():.4f} per-dim={[round(float(x), 4) for x in pd]}")
    last = torch.stack(hist[-max(1, len(hist) // 5):]).mean(0)
    return {"loss": float(last.mean()), **{f"loss_a{i}": float(x) for i, x in enumerate(last)}}


@torch.no_grad()
def eval_imitation(student, buf: SequenceBuffer, cfg: TrainCfg, device, n_batches=10, gen=None) -> float:
    student.eval()
    obs_keys = [k for k in buf.obs_keys() if k[4:] in student.uses]
    tot = []
    for _ in range(n_batches):
        win = buf.sample_windows(cfg.batch, cfg.window, gen)
        L, B = win["label"].shape[:2]
        h = student.init_state(B, device)
        for t in range(L):
            h = torch.where(win["is_first"][t].to(device)[:, None], torch.zeros_like(h), h)
            a, h = student({k[4:]: win[k][t].to(device).float() for k in obs_keys}, h)
            if t >= cfg.burn_in:
                tot.append(((a - win["label"][t].to(device)) ** 2).mean().item())
    return sum(tot) / len(tot)


# ------------------------------------------------------------------------------------------------ DAgger loop
@dataclass
class DaggerCfg:
    iterations: int = 5
    steps_per_iter: int = 256          # env steps per collection call (x num_envs samples)
    beta0: float = 1.0                 # iteration 0 = pure teacher (BC data)
    beta_decay: float = 0.5            # beta_k = beta0 * decay^k
    train: TrainCfg = field(default_factory=TrainCfg)
    out_dir: Optional[str] = None
    seed: int = 0
    buffer_max_steps: int = 2_000_000


def run_dagger(env, teacher, student, cfg: DaggerCfg, device, log: Callable = print) -> List[dict]:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    buf = SequenceBuffer(cfg.buffer_max_steps)
    col = DaggerCollector(env, teacher, student, device, store_keys=tuple(student.uses), seed=cfg.seed)
    history = []
    for k in range(cfg.iterations):
        beta = cfg.beta0 * (cfg.beta_decay ** k)
        t0 = time.time()
        chunk, stats = col.collect(cfg.steps_per_iter, beta)
        buf.add_chunk(chunk)
        if k == 0:  # freeze input normalisation on teacher-driven data
            student.fit_input_norms({key: buf.all_obs("obs/" + key, max_n=5000 if key == "grid" else 100_000).float()
                                     for key in student.norms})
        res = train_on_buffer(student, buf, cfg.train, device, gen, log)
        rec = {"iter": k, "beta": beta, "buffer_steps": len(buf), "collect_s": round(time.time() - t0, 2), **res,
               **stats.as_dict()}
        history.append(rec)
        log(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in rec.items() if kk != "by_driver"}))
        if cfg.out_dir:
            os.makedirs(cfg.out_dir, exist_ok=True)
            torch.save(student.state_dict(), os.path.join(cfg.out_dir, f"student_iter{k:02d}.pt"))
            with open(os.path.join(cfg.out_dir, "history.jsonl"), "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
    return history
