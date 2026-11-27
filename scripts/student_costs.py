"""Cost table (params, MACs, single-thread CPU latency, batch 1) for student configs and the NTNU teacher's
components. Mapping (grid construction) cost is NOT included yet: it needs our standalone ray-march grid builder
(AERIAL_GYM_PLAN.md §7).

    python scripts/student_costs.py [--ap_repo ~/ece780/ext/active-perception-RL-navigation] [--ag_repo ~/ece780/ext/aerial_gym_simulator]
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from students.models import build_student, count_macs, count_params, cpu_latency_ms  # noqa: E402
from teacher.ntnu_teacher import NTNUTeacher  # noqa: E402

STUDENTS = [
    {"name": "teacher_arch (from scratch)", "family": "teacher_arch"},
    {"name": "grid_mlp w=0.5 mlp 128-64 gru64", "family": "grid_mlp", "grid_width": 0.5, "mlp": [128, 64]},
    {"name": "nogrid_dce gru64", "family": "nogrid_dce", "rnn_size": 64},
    {"name": "nogrid_dce gru256", "family": "nogrid_dce", "rnn_size": 256},
    {"name": "nogrid_cnn 48x64 w=1", "family": "nogrid_cnn", "depth_hw": [48, 64], "width": 1.0},
    {"name": "nogrid_cnn 24x32 w=1", "family": "nogrid_cnn", "depth_hw": [24, 32], "width": 1.0},
    {"name": "nogrid_cnn 12x16 w=1 (DiffPhys-sized)", "family": "nogrid_cnn", "depth_hw": [12, 16], "width": 1.0},
    {"name": "nogrid_cnn 12x16 w=0.5", "family": "nogrid_cnn", "depth_hw": [12, 16], "width": 0.5},
    {"name": "nogrid_cnn 12x16 w=0.25", "family": "nogrid_cnn", "depth_hw": [12, 16], "width": 0.25},
]


def time_ms(fn, iters=100, warmup=10):
    ts = []
    with torch.no_grad():
        for i in range(warmup + iters):
            t0 = time.perf_counter(); fn()
            if i >= warmup:
                ts.append(time.perf_counter() - t0)
    ts.sort()
    return 1000 * ts[len(ts) // 2]


def macs_of(module, *inputs):
    tot = [0]
    hooks = []
    for m in module.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d)):
            hooks.append(m.register_forward_hook(lambda m, i, o: tot.__setitem__(0, tot[0] + o[0].numel() * m.weight[0].numel())))
        elif isinstance(m, torch.nn.Linear):
            hooks.append(m.register_forward_hook(lambda m, i, o: tot.__setitem__(0, tot[0] + m.in_features * m.out_features)))
        elif isinstance(m, torch.nn.GRU):
            hooks.append(m.register_forward_hook(lambda m, i, o: tot.__setitem__(0, tot[0] + 3 * (m.input_size + m.hidden_size) * m.hidden_size)))
    with torch.no_grad():
        module(*inputs)
    for h in hooks:
        h.remove()
    return tot[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ap_repo", default=os.path.expanduser("~/ece780/ext/active-perception-RL-navigation"))
    ap.add_argument("--ag_repo", default=os.path.expanduser("~/ece780/ext/aerial_gym_simulator"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "student_costs.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = []
    obs = {"state": torch.randn(1, 21), "dce": torch.randn(1, 64), "grid": torch.randint(0, 3, (1, 1, 21, 21, 21)).float(),
           "depth": torch.rand(1, 1, 135, 240)}
    for cfg in STUDENTS:
        m = build_student(cfg).eval()
        rows.append({"model": cfg["name"], "params": count_params(m), "macs": count_macs(m, obs),
                     "cpu_ms": round(cpu_latency_ms(m, obs, iters=100), 3), "uses": list(m.uses)})

    # teacher components
    ck = sorted(glob.glob(os.path.join(args.ap_repo, "examples/pre-trained_network/default_network/checkpoint_p0/best_*.pth")))
    t = NTNUTeacher.from_checkpoint(ck[0]) if ck else NTNUTeacher()
    o85 = torch.randn(1, 85); g = obs["grid"]; h = t.init_state(1)
    gn = t.norm_grid(g)
    rows.append({"model": "TEACHER grid encoder (3D ResNet)", "params": count_params(t.conv_head),
                 "macs": macs_of(t.conv_head, gn), "cpu_ms": round(time_ms(lambda: t.conv_head(gn)), 3)})
    z = torch.randn(1, 517)
    rows.append({"model": "TEACHER MLP+GRU+head", "params": count_params(t.mlp) + count_params(t.gru) + count_params(t.distribution_linear),
                 "macs": macs_of(t.mlp, z) + 3 * (64 + 64) * 64 + 64 * 12,
                 "cpu_ms": round(time_ms(lambda: t.distribution_linear(t.gru(t.mlp(z).unsqueeze(0), h.unsqueeze(0))[0][0])), 3)})
    rows.append({"model": "TEACHER full network (excl. DCE, excl. mapping)", "params": sum(r["params"] for r in rows[-2:]),
                 "macs": sum(r["macs"] for r in rows[-2:]), "cpu_ms": round(time_ms(lambda: t(o85, g, h)), 3)})
    vae_py = os.path.join(args.ag_repo, "aerial_gym/utils/vae/VAE.py")
    if os.path.exists(vae_py):
        spec = importlib.util.spec_from_file_location("ag_vae", vae_py)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        enc = mod.ImgEncoder(input_dim=1, latent_dim=64).eval()
        img = torch.rand(1, 1, 270, 480)
        rows.append({"model": "TEACHER DCE encoder (270x480, frozen)", "params": count_params(enc),
                     "macs": macs_of(enc, img), "cpu_ms": round(time_ms(lambda: enc(img), iters=30), 3)})
    rows.append({"model": "TEACHER mapping (ray-march + crop)", "params": 0, "macs": None, "cpu_ms": None,
                 "note": "TODO: standalone grid builder; sim does 135x240 rays x 101 samples per step"})

    print(f"{'model':48s} {'params':>10s} {'MMAC':>9s} {'cpu ms':>8s}")
    for r in rows:
        mm = f"{r['macs'] / 1e6:9.2f}" if r["macs"] else f"{'?':>9s}"
        ms = f"{r['cpu_ms']:8.3f}" if r["cpu_ms"] else f"{'?':>8s}"
        print(f"{r['model']:48s} {r['params']:10,d} {mm} {ms}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)
    print("wrote", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
