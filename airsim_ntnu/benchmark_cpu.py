"""Single-thread, batch-1 CPU latency & MAC breakdown: Full NTNU RL Teacher (incl. mapping) vs Distilled Student."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from airsim_ntnu.frames import CAM_HEIGHT, CAM_WIDTH, normalize_depth_m
from airsim_ntnu.occupancy_map import OccupancyMapper
from airsim_ntnu.policies import (
    DEFAULT_DAGGER_CKPT,
    DEFAULT_TEACHER_CKPT,
    DEFAULT_VAE_CKPT,
    DCEWrapper,
    EduardoStudentAgent,
    edu_student,
)
from teacher.ntnu_teacher import NTNUTeacher, teacher_param_breakdown


def time_fn(fn, warmup=10, iters=50):
    ts = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= warmup:
            ts.append(dt)
    ts.sort()
    return round(ts[len(ts) // 2], 3), round(float(np.percentile(ts, 95)), 3)


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    depth_m = rng.uniform(0.5, 8.5, size=(CAM_HEIGHT, CAM_WIDTH)).astype(np.float32)
    depth_norm = normalize_depth_m(depth_m)
    pos = np.array([-3.0, 0.0, 0.0], dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    ang = np.zeros(3, dtype=np.float64)
    goal = np.array([5.0, 0.0, 0.0], dtype=np.float64)
    prev = np.zeros(6, dtype=np.float64)

    # 1. Teacher components
    dce = DCEWrapper(DEFAULT_VAE_CKPT, device="cpu", sample_latent=False)
    teacher = NTNUTeacher.from_checkpoint(DEFAULT_TEACHER_CKPT, map_location="cpu")
    h = teacher.init_state(1, "cpu")
    obs85 = torch.zeros(1, 85)
    grid = torch.zeros(1, 1, 21, 21, 21)

    dce_med, dce_p95 = time_fn(lambda: dce.encode(depth_norm), warmup=5, iters=30)
    pol_med, pol_p95 = time_fn(lambda: teacher(obs85, grid, h), warmup=10, iters=60)
    # Break down grid encoder vs MLP+GRU+head
    grid_med, _ = time_fn(lambda: teacher.conv_head(grid), warmup=10, iters=60)
    z_in = torch.zeros(1, 517)
    head_med, _ = time_fn(lambda: teacher.distribution_linear(teacher.gru(teacher.mlp(z_in).unsqueeze(0), h.unsqueeze(0))[0].squeeze(0)), warmup=10, iters=60)

    # Occupancy mapper (exact Warp-equivalent vs fast AirSim stride-2)
    m_exact = OccupancyMapper(pixel_stride=1, n_free_steps=101)
    m_fast = OccupancyMapper(pixel_stride=2, n_free_steps=51)
    map_ex_med, map_ex_p95 = time_fn(lambda: (m_exact.update(depth_m, pos, R), m_exact.extract_local_grid(pos, R)), warmup=3, iters=15)
    map_fa_med, map_fa_p95 = time_fn(lambda: (m_fast.update(depth_m, pos, R), m_fast.extract_local_grid(pos, R)), warmup=5, iters=30)

    # 2. Eduardo's distilled student (full step incl. depth preprocess + state build + GRU)
    stu = EduardoStudentAgent("dagger_r4", "DAgger r4", DEFAULT_DAGGER_CKPT, (0, 255, 0), device="cpu")
    stu.reset()
    stu_med, stu_p95 = time_fn(
        lambda: stu.step(depth_m, pos, R, vel, ang, goal, 0.0, 0.0, R, prev),
        warmup=20, iters=150,
    )

    dce_params = sum(p.numel() for p in dce.encoder.parameters())
    t_pb = teacher_param_breakdown(teacher)
    t_policy_params = sum(t_pb.values())
    stu_params = sum(p.numel() for p in stu.policy.net.parameters())
    stu_macs = int(edu_student.count_macs(stu.policy.net))

    report = {
        "cpu_threads": 1,
        "batch_size": 1,
        "teacher": {
            "params_total": dce_params + t_policy_params,
            "params_dce_encoder": dce_params,
            "params_policy_breakdown": t_pb,
            "macs_nn_total": 382_189_944,
            "latency_ms": {
                "dce_encoder": {"median": dce_med, "p95": dce_p95},
                "grid_encoder_3d": {"median": grid_med},
                "mlp_gru_head": {"median": head_med},
                "policy_total": {"median": pol_med, "p95": pol_p95},
                "mapping_fast_51x8k": {"median": map_fa_med, "p95": map_fa_p95},
                "mapping_exact_101x32k": {"median": map_ex_med, "p95": map_ex_p95},
                "end_to_end_nn_only": round(dce_med + pol_med, 3),
                "end_to_end_with_fast_map": round(dce_med + pol_med + map_fa_med, 3),
                "end_to_end_with_exact_map": round(dce_med + pol_med + map_ex_med, 3),
            },
        },
        "student_dagger_r4": {
            "params_total": stu_params,
            "macs_total": stu_macs,
            "latency_ms": {"end_to_end": {"median": stu_med, "p95": stu_p95}},
        },
        "ratios_teacher_over_student": {
            "params": round((dce_params + t_policy_params) / stu_params, 2),
            "macs": round(382_189_944 / stu_macs, 1),
            "latency_nn_only": round((dce_med + pol_med) / stu_med, 1),
            "latency_with_fast_map": round((dce_med + pol_med + map_fa_med) / stu_med, 1),
            "latency_with_exact_map": round((dce_med + pol_med + map_ex_med) / stu_med, 1),
        },
    }
    os.makedirs(os.path.join(ROOT, "results", "airsim_ntnu"), exist_ok=True)
    out = os.path.join(ROOT, "results", "airsim_ntnu", "cpu_cost_breakdown.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
