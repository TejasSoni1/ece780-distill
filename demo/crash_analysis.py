"""What did crashed AirSim runs hit? Reads demo/out/course_*.json."""
import glob
import json
import math
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else "demo/out/course_*.json"
for fn in sorted(glob.glob(pat)):
    c = json.load(open(fn))
    for r in c["runs"]:
        if r["outcome"] != "crash":
            continue
        name = r["collided_with"]
        last = r["traj"][-1]
        info = "?"
        if name.startswith("ece780_obs_"):
            o = c["obstacles"][int(name.split("_")[-1])]
            zc = o["z"]
            top, bot = zc - o["sz"] / 2, zc + o["sz"] / 2
            d_xy = math.hypot(o["x"] - last[1], o["y"] - last[2])
            info = (f"{o['kind']:6s} r/half={o['sx'] / 2:.2f} z[{top:+.1f},{bot:+.1f}] drone z={last[3]:+.2f} "
                    f"d_xy(centre)={d_xy:.2f}")
        print(f"{fn.split('course_')[-1]:16s} {r['policy']:3s} t={r['time_s']:5.1f} v={last[4]:4.1f} hit {name}: {info}")
