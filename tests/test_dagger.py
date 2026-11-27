"""Unit tests for the sim-agnostic DAgger pipeline. Run from the project root:  python -m pytest -q tests
CPU-only and small (a few seconds each)."""
import copy
import glob
import os

import pytest
import torch

from distill.dagger import DaggerCfg, DaggerCollector, SequenceBuffer, TrainCfg, eval_imitation, run_dagger, train_on_buffer
from distill.interface import teacher_inputs
from distill.mock_env import MockNavEnv
from students.models import build_student, count_macs, count_params, cpu_latency_ms
from teacher.ntnu_teacher import NTNUTeacher

DEV = torch.device("cpu")
CKPT = sorted(glob.glob(os.path.expanduser(
    "~/ece780/ext/active-perception-RL-navigation/examples/pre-trained_network/default_network/checkpoint_p0/best_*.pth")))


def random_teacher(seed=0):
    torch.manual_seed(seed)
    return NTNUTeacher()  # random weights, identity-ish normalisation: a deterministic recurrent "expert"


# ---------------------------------------------------------------------------------------------- mock env
def test_mock_env_semantics():
    env = MockNavEnv(num_envs=4, episode_len=10, seed=1)
    obs = env.reset()
    assert obs["state"].shape == (4, 21) and obs["dce"].shape == (4, 64)
    assert obs["grid"].shape == (4, 1, 21, 21, 21) and obs["depth"].shape == (4, 1, 36, 64)
    assert set(obs["grid"].unique().tolist()) <= {0.0, 1.0, 2.0}
    assert (obs["grid"] > 0).any(), "grid should contain observed voxels after the first render"
    state_ref = obs["state"]
    seen_trunc = False
    for _ in range(25):
        obs2, term, trunc, info = env.step(torch.zeros(4, 6))
        assert obs2["state"] is state_ref, "mock env must overwrite obs in place (tests clone-safety)"
        assert not (info["successes"] & ~trunc).any(), "success only at truncation"
        assert not (term & trunc).any()
        seen_trunc |= bool(trunc.any())
    assert seen_trunc


# ---------------------------------------------------------------------------------------------- collector
def test_collector_clones_and_shadow_teacher_consistency():
    env = MockNavEnv(num_envs=6, episode_len=15, seed=2)
    teacher = random_teacher(1)
    student = build_student({"family": "teacher_arch"})
    col = DaggerCollector(env, teacher, student, DEV, store_keys=("state", "dce", "grid"), seed=0)
    first_state = col.obs["state"].clone()
    chunk, stats = col.collect(40, beta=0.0)  # student drives everything; teacher only labels (shadow mode)
    # 1) clone safety: stored first obs equals what the env showed at that time, not the later in-place value
    assert torch.equal(chunk["obs/state"][0], first_state)
    assert not torch.equal(chunk["obs/state"][0], col.obs["state"])
    # 2) episodes ended and were attributed to the student
    assert stats.total() > 0 and stats.by_driver["teacher"] == [0, 0, 0]
    assert chunk["is_first"][0].all() and chunk["is_first"][1:].any()
    # 3) shadow-teacher consistency: replay teacher offline on stored obs with resets at is_first -> same labels
    T, N = chunk["label"].shape[:2]
    h = teacher.init_state(N, DEV)
    for t in range(T):
        h = torch.where(chunk["is_first"][t][:, None], torch.zeros_like(h), h)
        o = {"state": chunk["obs/state"][t], "dce": chunk["obs/dce"][t], "grid": chunk["obs/grid"][t].float()}
        a, _, h = teacher(*teacher_inputs(o), h)
        assert torch.allclose(a, chunk["label"][t], atol=1e-5), f"label mismatch at t={t}"
    # 4) executed actions are the student's (beta=0), labels are the teacher's
    assert not torch.allclose(chunk["exec"], chunk["label"])


def test_beta_mixture_per_episode():
    env = MockNavEnv(num_envs=16, episode_len=8, seed=3)
    col = DaggerCollector(env, random_teacher(), build_student({"family": "nogrid_dce"}), DEV,
                          store_keys=("state", "dce"), seed=1)
    chunk, _ = col.collect(64, beta=0.5)
    td, first = chunk["teacher_drives"], chunk["is_first"]
    # driver constant within an episode
    for n in range(16):
        for t in range(1, td.shape[0]):
            if not first[t, n]:
                assert td[t, n] == td[t - 1, n]
    frac = td.float().mean().item()
    assert 0.2 < frac < 0.8


# ---------------------------------------------------------------------------------------------- buffer
def test_windows_stay_within_one_env_and_are_contiguous():
    T, N = 50, 5
    t_idx = torch.arange(T).float()[:, None].expand(T, N)
    n_idx = torch.arange(N).float()[None, :].expand(T, N)
    chunk = {"obs/state": torch.stack([t_idx, n_idx], -1), "label": torch.zeros(T, N, 6),
             "is_first": torch.zeros(T, N, dtype=torch.bool)}
    buf = SequenceBuffer()
    buf.add_chunk(chunk)
    win = buf.sample_windows(32, 16, torch.Generator().manual_seed(0))
    s = win["obs/state"]  # (L,B,2)
    assert s.shape[:2] == (16, 32)
    assert torch.all(s[..., 1] == s[0:1, :, 1]), "window mixes envs"
    assert torch.all(s[1:, :, 0] - s[:-1, :, 0] == 1), "window not contiguous in time"


# ---------------------------------------------------------------------------------------------- learning
@pytest.mark.parametrize("family", ["teacher_arch", "nogrid_dce", "nogrid_cnn"])
def test_dagger_reduces_imitation_error(family):
    torch.manual_seed(0)
    env = MockNavEnv(num_envs=8, episode_len=30, seed=4)
    teacher = random_teacher(2)
    student = build_student({"family": family})
    cfg = DaggerCfg(iterations=3, steps_per_iter=48, train=TrainCfg(updates=120, batch=16, window=16, burn_in=4, lr=2e-3))
    # untrained student error on teacher-driven data
    buf0 = SequenceBuffer()
    col = DaggerCollector(env, teacher, student, DEV, store_keys=tuple(student.uses), seed=5)
    chunk, _ = col.collect(48, beta=1.0)
    buf0.add_chunk(chunk)
    student.fit_input_norms({k: buf0.all_obs("obs/" + k).float() for k in student.norms})
    before = eval_imitation(student, buf0, cfg.train, DEV, gen=torch.Generator().manual_seed(1))
    hist = run_dagger(MockNavEnv(num_envs=8, episode_len=30, seed=6), teacher, student, cfg, DEV, log=lambda *a: None)
    after = eval_imitation(student, buf0, cfg.train, DEV, gen=torch.Generator().manual_seed(1))
    assert len(hist) == 3 and hist[-1]["beta"] == 0.25
    assert after < 0.5 * before, f"{family}: imitation MSE {before:.4f} -> {after:.4f}"


@pytest.mark.skipif(not CKPT, reason="NTNU checkpoint not present")
def test_real_teacher_runs_in_mock_env():
    env = MockNavEnv(num_envs=4, episode_len=20, seed=7)
    teacher = NTNUTeacher.from_checkpoint(CKPT[0])
    obs = env.reset()
    h = teacher.init_state(4)
    for _ in range(30):
        a, log_std, h = teacher(*teacher_inputs(obs), h)
        assert torch.isfinite(a).all() and torch.isfinite(log_std).all()
        obs, term, trunc, _ = env.step(a)
        h[term | trunc] = 0


# ---------------------------------------------------------------------------------------------- cost accounting
def test_cost_accounting_runs():
    env = MockNavEnv(num_envs=2, seed=8)
    obs = {k: v.clone() for k, v in env.reset().items()}
    for cfg in ({"family": "teacher_arch"}, {"family": "nogrid_dce"}, {"family": "nogrid_cnn"},
                {"family": "nogrid_cnn", "width": 0.5, "depth_hw": (12, 16)}):
        m = build_student(cfg)
        assert count_params(m) > 0 and count_macs(m, obs) > 0
        assert cpu_latency_ms(m, obs, iters=5, warmup=2) > 0
