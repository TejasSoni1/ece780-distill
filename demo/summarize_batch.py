"""Summarize an AirSim batch (demo/out/batch_*.json) into a markdown table (per policy x target speed)."""
import json
import math
import sys
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


rows = json.load(open(sys.argv[1]))
g = defaultdict(list)
for r in rows:
    g[(r["policy"], r["speed_cmd"])].append(r)
    g[(r["policy"], "all")].append(r)
print("| policy | target speed | courses | goal (success) | crash | timeout | avg speed (all runs) | max speed | time to goal (successes) |")
print("|---|---|---|---|---|---|---|---|---|")
for pol in ("A0", "A1", "B"):
    for sp in sorted({k[1] for k in g if k[0] == pol and k[1] != "all"}) + ["all"]:
        rs = g.get((pol, sp))
        if not rs:
            continue
        n = len(rs)
        ok = [r for r in rs if r["outcome"] == "goal"]
        cr = sum(r["outcome"] == "crash" for r in rs)
        to = sum(r["outcome"] == "timeout" for r in rs)
        lo, hi = wilson(len(ok), n)
        avg = sum(r["avg_speed"] for r in rs) / n
        mx = sum(r["max_speed"] for r in rs) / n
        tt = (sum(r["time_s"] for r in ok) / len(ok)) if ok else float("nan")
        spl = f"{sp:g} m/s" if sp != "all" else "**all**"
        print(f"| {pol} | {spl} | {n} | {len(ok)}/{n}" + (f" ({lo:.2f}–{hi:.2f})" if sp == "all" else "")
              + f" | {cr} | {to} | {avg:.1f} m/s | {mx:.1f} m/s | {tt:.1f} s |")
