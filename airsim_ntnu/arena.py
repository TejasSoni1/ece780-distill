"""Visually rich, paper-matched enclosed corridor arena generator for Microsoft AirSim.

Matches the NTNU active-perception RL evaluation environment (arXiv 2602.01266v1 §III.D &
active-perception-RL-navigation/src/config/env/env_active_camera_with_*obstacles.py + ceiling):
  - Enclosed 3D corridor box: L x W x H in [10, 12] x [5, 8] x [4, 6] m (floor, 4 walls, AND ceiling).
  - Exact Aerial Gym obstacle primitives (from resources/models/environment_assets/objects/*.urdf):
      * 0.1 x 0.5 x 0.5 m plate
      * 0.1 x 1.0 x 1.0 m plate
      * 0.1 x 0.1 x 2.0 m cuboidal rod
      * 0.4 x 0.4 x 0.4 m cube
      * optional 0.1 x 1.2 x 3.0 m vertical panel (training env)
  - Randomized 3D positions in x=[0.30,0.80], y=[0.05,0.90], z=[0.05,0.90] and 3D orientations [-pi, pi]^3.
  - Start: x in [0.10, 0.20], y,z in [0.15, 0.85], yaw in [-pi/2, +pi/2].
  - Goal:  x in [0.90, 0.94], y,z in [0.10, 0.90].
  - High-contrast procedural architectural textures applied via simSetObjectMaterialFromTexture so the
    Unreal Engine chase & FPV cameras look sharp and presentation-ready.
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Dict, List, Tuple

import airsim
import cv2
import numpy as np
from airsim.types import Pose, Quaternionr, Vector3r

from airsim_ntnu.frames import arena_flu_to_ned_pos, euler_xyz_to_rotmat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_DIR = os.path.join(ROOT, "airsim_ntnu", "assets", "textures")

# Open ground east of Blocks' static geometry (GROUND_Z = +1.0 NED)
# Arena FLU origin (0, 0, 0) maps to NED (100.0, 0.0, -2.0), so FLU z = -3.0 sits on GROUND_Z = +1.0 NED.
ARENA_ORIGIN_NED = np.array([100.0, 0.0, -2.0], dtype=np.float64)
WALL_THICK = 0.25

# Exact Aerial Gym primitive dimensions (m) in local object frame (sx, sy, sz)
OBSTACLE_SPECS = [
    ("plate_05", (0.10, 0.50, 0.50), "obs_cobalt"),
    ("plate_10", (0.10, 1.00, 1.00), "obs_hazard"),
    ("rod_20",   (0.10, 0.10, 2.00), "obs_coral"),
    ("cube_04",  (0.40, 0.40, 0.40), "obs_teal"),
]
PANEL_SPEC = ("panel", (0.10, 1.20, 3.00), "obs_hazard")


# ---------------------------------------------------------------------------- Procedural Architectural Textures
def ensure_textures() -> Dict[str, str]:
    """Generate crisp architectural & obstacle PNG textures once and return {key: abs_path}."""
    os.makedirs(TEX_DIR, exist_ok=True)
    paths = {
        "floor": os.path.join(TEX_DIR, "floor_lab_bright.png"),
        "wall": os.path.join(TEX_DIR, "wall_corridor.png"),
        "ceiling": os.path.join(TEX_DIR, "ceiling_bay.png"),
        "goal_wall": os.path.join(TEX_DIR, "wall_goal.png"),
        "start_wall": os.path.join(TEX_DIR, "wall_start.png"),
        "obs_hazard": os.path.join(TEX_DIR, "obs_hazard.png"),
        "obs_cobalt": os.path.join(TEX_DIR, "obs_cobalt.png"),
        "obs_coral": os.path.join(TEX_DIR, "obs_coral.png"),
        "obs_teal": os.path.join(TEX_DIR, "obs_teal.png"),
    }
    if all(os.path.exists(p) for p in paths.values()):
        return paths

    S = 512

    # 1. Bright brushed-concrete robotics lab floor (high contrast against the dark quadrotor!)
    img = np.full((S, S, 3), (218, 222, 226), np.uint8)
    for k in range(0, S, 64):
        cv2.line(img, (k, 0), (k, S), (186, 192, 198), 2)
        cv2.line(img, (0, k), (S, k), (186, 192, 198), 2)
    for k in range(0, S, 128):
        cv2.line(img, (k, 0), (k, S), (146, 154, 164), 3)
        cv2.line(img, (0, k), (S, k), (146, 154, 164), 3)
    # Crisp dark-slate runway center dashes
    for y in range(24, S, 64):
        cv2.rectangle(img, (S // 2 - 4, y), (S // 2 + 4, y + 32), (105, 118, 134), -1)
    # Perimeter safety trim
    cv2.rectangle(img, (6, 6), (S - 6, S - 6), (40, 175, 225), 5)
    cv2.imwrite(paths["floor"], img)

    # 2. Industrial corridor wall: clean light architectural concrete panels with teal accent band
    img = np.full((S, S, 3), (188, 194, 200), np.uint8)
    # Lower wainscoting
    img[int(S * 0.72):, :] = (118, 125, 134)
    # Horizontal cyan/teal telemetry accent band
    img[int(S * 0.68):int(S * 0.72), :] = (180, 140, 35)
    # Vertical architectural panel seams
    for x in range(0, S, 128):
        cv2.line(img, (x, 0), (x, S), (135, 142, 150), 3)
    cv2.line(img, (0, int(S * 0.34)), (S, int(S * 0.34)), (155, 162, 170), 2)
    # Subtle directional chevrons along upper panel
    for x in range(64, S, 128):
        pts = np.array([[x - 16, 100], [x + 8, 124], [x - 16, 148]], np.int32)
        cv2.polylines(img, [pts], False, (145, 158, 170), 4, cv2.LINE_AA)
    cv2.imwrite(paths["wall"], img)

    # 3. Ceiling: bright studio bay with recessed LED light strips and truss ribs
    img = np.full((S, S, 3), (210, 215, 222), np.uint8)
    for x in range(0, S, 128):
        cv2.rectangle(img, (x, 0), (x + 12, S), (145, 152, 162), -1)
    for y in range(48, S, 128):
        cv2.rectangle(img, (28, y), (S - 28, y + 36), (250, 252, 255), -1)
        cv2.rectangle(img, (28, y), (S - 28, y + 36), (170, 185, 200), 2)
    cv2.imwrite(paths["ceiling"], img)

    # 4. Goal wall: deep charcoal tech wall with emerald target-zone accent frame
    img = np.full((S, S, 3), (62, 70, 68), np.uint8)
    for k in range(0, S, 64):
        cv2.line(img, (k, 0), (k, S), (78, 88, 84), 2)
        cv2.line(img, (0, k), (S, k), (78, 88, 84), 2)
    cv2.rectangle(img, (24, 24), (S - 24, S - 24), (80, 215, 120), 10)
    cv2.imwrite(paths["goal_wall"], img)

    # 5. Start wall: cool slate with subtle blue trim
    img = np.full((S, S, 3), (78, 82, 92), np.uint8)
    for k in range(0, S, 64):
        cv2.line(img, (k, 0), (k, S), (96, 102, 114), 2)
    cv2.rectangle(img, (24, 24), (S - 24, S - 24), (220, 150, 50), 8)
    cv2.imwrite(paths["start_wall"], img)

    # 6. Obstacle: Hazard Amber/Charcoal diagonal stripes (large plates & panels)
    img = np.full((S, S, 3), (42, 46, 52), np.uint8)
    yy, xx = np.mgrid[0:S, 0:S]
    stripe = ((xx + yy) // 42) % 2 == 0
    img[stripe] = (32, 148, 242)  # vivid amber-orange BGR
    cv2.rectangle(img, (0, 0), (S - 1, S - 1), (25, 28, 32), 18)
    cv2.imwrite(paths["obs_hazard"], img)

    # 7. Obstacle: Cobalt Blue metallic panel (0.5x0.5 plates)
    img = np.full((S, S, 3), (195, 105, 32), np.uint8)  # vibrant cobalt BGR
    cv2.rectangle(img, (24, 24), (S - 24, S - 24), (230, 160, 75), 8)
    cv2.line(img, (24, 24), (S - 24, S - 24), (165, 85, 25), 4)
    cv2.line(img, (S - 24, 24), (24, S - 24), (165, 85, 25), 4)
    cv2.rectangle(img, (0, 0), (S - 1, S - 1), (60, 45, 35), 14)
    cv2.imwrite(paths["obs_cobalt"], img)

    # 8. Obstacle: High-visibility Coral-Red / White striped beam (2m rods)
    img = np.full((S, S, 3), (58, 66, 228), np.uint8)  # coral-red BGR
    for y in range(0, S, 96):
        cv2.rectangle(img, (0, y), (S, y + 26), (238, 240, 245), -1)
    cv2.imwrite(paths["obs_coral"], img)

    # 9. Obstacle: Brushed Teal Technical Crate (0.4m cubes)
    img = np.full((S, S, 3), (145, 168, 42), np.uint8)  # rich teal BGR
    cv2.rectangle(img, (28, 28), (S - 28, S - 28), (195, 215, 95), 10)
    for cx, cy in ((56, 56), (S - 56, 56), (56, S - 56), (S - 56, S - 56)):
        cv2.circle(img, (cx, cy), 14, (55, 65, 65), -1)
    cv2.rectangle(img, (0, 0), (S - 1, S - 1), (45, 55, 55), 14)
    cv2.imwrite(paths["obs_teal"], img)

    return paths


def flu_euler_to_airsim_quat(roll_flu: float, pitch_flu: float, yaw_flu: float) -> Quaternionr:
    """Convert FLU object orientation (roll, pitch, yaw) to AirSim NED Quaternionr via R_ned = S @ R_flu @ S."""
    R_flu = euler_xyz_to_rotmat(roll_flu, pitch_flu, yaw_flu)
    S = np.diag([1.0, -1.0, -1.0])
    R = S @ R_flu @ S
    # Rotation matrix -> quaternion (w, x, y, z)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return Quaternionr(float(x), float(y), float(z), float(w))


# ---------------------------------------------------------------------------- Course Generation
def make_corridor_episode(
    seed: int,
    n_obstacles: int = 30,
    ceiling: bool = True,
    panels: int = 0,
    randomize_bounds: bool = True,
    fixed_yaw_zero: bool = False,
) -> Dict:
    """Sample one corridor episode matching NTNU's Aerial Gym eval protocol (in arena FLU coordinates).

    Returns a JSON-serializable episode dict with bounds_min/max, start_flu, start_yaw_flu, goal_flu,
    walls (6 or 5 cubes), and obstacles (n_obstacles + panels cubes with full 3D pose).
    """
    rng = random.Random(seed)
    if randomize_bounds:
        lo = [rng.uniform(-6.0, -5.0), rng.uniform(-4.0, -2.5), rng.uniform(-3.0, -2.0)]
        hi = [rng.uniform(5.0, 6.0),   rng.uniform(2.5, 4.0),   rng.uniform(2.0, 3.0)]
    else:
        lo = [-6.0, -4.0, -3.0]
        hi = [6.0,   4.0,  3.0]
    ext = [hi[i] - lo[i] for i in range(3)]

    def ratio_pt(rx, ry, rz):
        return [lo[0] + rx * ext[0], lo[1] + ry * ext[1], lo[2] + rz * ext[2]]

    # Start & goal (exact ratios from active_camera_quad_config.py & task_config_example.py)
    start_flu = ratio_pt(rng.uniform(0.10, 0.20), rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85))
    # Keep start slightly clear of floor/ceiling (0.6 m margin for AirSim quad height + hover settle)
    start_flu[2] = float(np.clip(start_flu[2], lo[2] + 0.7, hi[2] - 0.7))
    start_yaw_flu = 0.0 if fixed_yaw_zero else rng.uniform(-math.pi / 2.0, math.pi / 2.0)

    goal_flu = ratio_pt(rng.uniform(0.90, 0.94), rng.uniform(0.10, 0.90), rng.uniform(0.10, 0.90))
    goal_flu[2] = float(np.clip(goal_flu[2], lo[2] + 0.6, hi[2] - 0.6))

    # Build enclosing corridor walls (inner surface sits exactly at lo/hi)
    cx, cy, cz = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0
    L, W, H = ext
    T = WALL_THICK
    walls = [
        {"name": "floor",      "pos_flu": [cx, cy, lo[2] - T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "floor"},
        {"name": "left_wall",  "pos_flu": [cx, hi[1] + T / 2, cz], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "right_wall", "pos_flu": [cx, lo[1] - T / 2, cz], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "front_wall", "pos_flu": [hi[0] + T / 2, cy, cz], "scale": [T, W + 2 * T, H + 2 * T], "tex": "goal_wall"},
        {"name": "back_wall",  "pos_flu": [lo[0] - T / 2, cy, cz], "scale": [T, W + 2 * T, H + 2 * T], "tex": "start_wall"},
    ]
    if ceiling:
        walls.append({"name": "ceiling", "pos_flu": [cx, cy, hi[2] + T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "ceiling"})

    # Sample obstacles matching object_asset_params
    obstacles = []
    start_arr = np.array(start_flu)
    goal_arr = np.array(goal_flu)
    attempts = 0
    while len(obstacles) < n_obstacles and attempts < n_obstacles * 20 + 100:
        attempts += 1
        kind, scale, tex = rng.choice(OBSTACLE_SPECS)
        p = ratio_pt(rng.uniform(0.30, 0.80), rng.uniform(0.05, 0.90), rng.uniform(0.05, 0.90))
        p_arr = np.array(p)
        half_r = 0.5 * math.sqrt(scale[0] ** 2 + scale[1] ** 2 + scale[2] ** 2)
        if np.linalg.norm(p_arr - start_arr) < 1.35 + half_r:
            continue
        if np.linalg.norm(p_arr - goal_arr) < 1.05 + half_r:
            continue
        rpy = [rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)]
        obstacles.append({
            "kind": kind,
            "pos_flu": p,
            "scale": list(scale),
            "rpy_flu": rpy,
            "tex": tex,
        })

    # Optional vertical panels (as in EnvActiveCameraWithObstaclesCfg training env)
    for _ in range(panels):
        kind, scale, tex = PANEL_SPEC
        for _try in range(25):
            p = ratio_pt(rng.uniform(0.30, 0.80), rng.uniform(0.10, 0.90), rng.uniform(0.20, 0.80))
            p_arr = np.array(p)
            if np.linalg.norm(p_arr - start_arr) > 1.8 and np.linalg.norm(p_arr - goal_arr) > 1.5:
                obstacles.append({
                    "kind": kind,
                    "pos_flu": p,
                    "scale": list(scale),
                    "rpy_flu": [0.0, 0.0, rng.uniform(-math.pi / 3.0, math.pi / 3.0)],
                    "tex": tex,
                })
                break

    return {
        "preset": "corridor",
        "seed": seed,
        "n_obstacles": len(obstacles),
        "ceiling": ceiling,
        "bounds_min": lo,
        "bounds_max": hi,
        "origin_ned": ARENA_ORIGIN_NED.tolist(),
        "start_flu": start_flu,
        "start_yaw_flu": start_yaw_flu,
        "goal_flu": goal_flu,
        "walls": walls,
        "obstacles": obstacles,
    }


def make_showcase_corridor(seed: int = 42) -> Dict:
    """Curated, visually dramatic cluttered corridor inspired by Fig. 6 of arXiv 2602.01266v1:
    12 m x 6 m x 5 m enclosed bay with staggered panels + floating beams/cubes requiring active
    pan-tilt scanning and 3D slalom maneuvers."""
    rng = random.Random(seed)
    lo = [-6.0, -3.0, -2.5]
    hi = [6.0,   3.0,  2.5]
    L, W, H = 12.0, 6.0, 5.0
    T = WALL_THICK
    walls = [
        {"name": "floor",      "pos_flu": [0.0, 0.0, lo[2] - T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "floor"},
        {"name": "ceiling",    "pos_flu": [0.0, 0.0, hi[2] + T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "ceiling"},
        {"name": "left_wall",  "pos_flu": [0.0, hi[1] + T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "right_wall", "pos_flu": [0.0, lo[1] - T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "front_wall", "pos_flu": [hi[0] + T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "goal_wall"},
        {"name": "back_wall",  "pos_flu": [lo[0] - T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "start_wall"},
    ]
    obstacles = [
        # Three staggered architectural baffle panels (matching Aerial Gym panel.urdf 1.2 x 3.0 m)
        {"kind": "panel", "pos_flu": [-2.0,  1.2, -0.2], "scale": [0.15, 1.3, 3.0], "rpy_flu": [0.0, 0.0,  0.15], "tex": "obs_hazard"},
        {"kind": "panel", "pos_flu": [ 0.5, -1.2,  0.2], "scale": [0.15, 1.3, 3.0], "rpy_flu": [0.0, 0.0, -0.15], "tex": "obs_hazard"},
        {"kind": "panel", "pos_flu": [ 2.9,  1.1, -0.1], "scale": [0.15, 1.3, 3.0], "rpy_flu": [0.0, 0.0,  0.10], "tex": "obs_hazard"},
    ]
    # Add 15 scattered geometric obstacles around the baffles
    start_flu = [-4.8, -0.4, 0.0]
    goal_flu = [5.0, 0.3, 0.2]
    for _ in range(15):
        kind, scale, tex = rng.choice(OBSTACLE_SPECS)
        for _try in range(25):
            p = [rng.uniform(-3.0, 3.8), rng.uniform(-2.5, 2.5), rng.uniform(-1.8, 1.8)]
            if (np.linalg.norm(np.array(p) - np.array(start_flu)) > 1.9
                and np.linalg.norm(np.array(p) - np.array(goal_flu)) > 1.5):
                rpy = [rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)]
                obstacles.append({"kind": kind, "pos_flu": p, "scale": list(scale), "rpy_flu": rpy, "tex": tex})
                break
    return {
        "preset": "showcase",
        "seed": seed,
        "n_obstacles": len(obstacles),
        "ceiling": True,
        "bounds_min": lo,
        "bounds_max": hi,
        "origin_ned": ARENA_ORIGIN_NED.tolist(),
        "start_flu": start_flu,
        "start_yaw_flu": 0.35,  # angled slightly off-axis so active camera turns & scans immediately
        "goal_flu": goal_flu,
        "walls": walls,
        "obstacles": obstacles,
    }


def make_long_corridor(seed: int, length: float = 20.0, n_obstacles: int = 45, panels: int = 3) -> Dict:
    """Long-horizon stress test: 20 m x 7 m x 5 m enclosed corridor (~17.5 m flight, 2x training distance)."""
    rng = random.Random(seed)
    half_l = length / 2.0
    lo = [-half_l, -3.5, -2.5]
    hi = [ half_l,  3.5,  2.5]
    ext = [hi[i] - lo[i] for i in range(3)]
    L, W, H = ext
    T = WALL_THICK
    walls = [
        {"name": "floor",      "pos_flu": [0.0, 0.0, lo[2] - T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "floor"},
        {"name": "ceiling",    "pos_flu": [0.0, 0.0, hi[2] + T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "ceiling"},
        {"name": "left_wall",  "pos_flu": [0.0, hi[1] + T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "right_wall", "pos_flu": [0.0, lo[1] - T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "front_wall", "pos_flu": [hi[0] + T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "goal_wall"},
        {"name": "back_wall",  "pos_flu": [lo[0] - T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "start_wall"},
    ]
    start_flu = [lo[0] + rng.uniform(1.2, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-1.2, 1.2)]
    goal_flu = [hi[0] - rng.uniform(1.0, 1.6), rng.uniform(-2.2, 2.2), rng.uniform(-1.2, 1.2)]
    start_yaw_flu = rng.uniform(-math.pi / 2.0, math.pi / 2.0)

    obstacles = []
    start_arr, goal_arr = np.array(start_flu), np.array(goal_flu)
    # Place vertical baffle panels evenly along the corridor
    for pi in range(panels):
        px = lo[0] + (pi + 1.0) / (panels + 1.0) * L + rng.uniform(-0.8, 0.8)
        py = (1.3 if pi % 2 == 0 else -1.3) + rng.uniform(-0.5, 0.5)
        obstacles.append({
            "kind": "panel",
            "pos_flu": [px, py, rng.uniform(-0.4, 0.4)],
            "scale": [0.12, 1.3, 3.0],
            "rpy_flu": [0.0, 0.0, rng.uniform(-math.pi / 4.0, math.pi / 4.0)],
            "tex": "obs_hazard",
        })
    attempts = 0
    while len(obstacles) < n_obstacles + panels and attempts < n_obstacles * 20 + 200:
        attempts += 1
        kind, scale, tex = rng.choice(OBSTACLE_SPECS)
        p = [rng.uniform(lo[0] + 3.0, hi[0] - 2.4), rng.uniform(lo[1] + 0.4, hi[1] - 0.4), rng.uniform(lo[2] + 0.4, hi[2] - 0.4)]
        half_r = 0.5 * math.sqrt(scale[0] ** 2 + scale[1] ** 2 + scale[2] ** 2)
        if np.linalg.norm(np.array(p) - start_arr) < 1.5 + half_r or np.linalg.norm(np.array(p) - goal_arr) < 1.2 + half_r:
            continue
        rpy = [rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)]
        obstacles.append({"kind": kind, "pos_flu": p, "scale": list(scale), "rpy_flu": rpy, "tex": tex})

    return {
        "preset": "long_corridor",
        "seed": seed,
        "n_obstacles": len(obstacles),
        "ceiling": True,
        "bounds_min": lo,
        "bounds_max": hi,
        "origin_ned": [108.0, 0.0, -1.5],  # shifted east so [-10, +10] sits cleanly in x in [98, 118]
        "start_flu": start_flu,
        "start_yaw_flu": start_yaw_flu,
        "goal_flu": goal_flu,
        "walls": walls,
        "obstacles": obstacles,
        "max_steps": 280,  # 28.0 s budget for ~17.5 m flight
    }


def make_l_turn_corridor(seed: int, n_obstacles: int = 16) -> Dict:
    """Blind 90-degree L-turn corridor inspired by Fig. 7 of arXiv 2602.01266v1.

    Footprint: 12 m x 12 m x 5 m (x in [-6, 6], y in [-6, 6], z in [-2.5, 2.5]).
      - Entry leg along +x:  x in [-6, +6], y in [-6, -1.0]  (5.0 m wide)
      - Exit leg along +y:   x in [+1.0, +6], y in [-1.0, +6] (5.0 m wide)
      - Solid interior corner block fills x in [-6, +1.0], y in [-1.0, +6] so the goal is
        completely occluded behind the 90-degree corner at start!
    """
    rng = random.Random(seed)
    lo = [-6.0, -6.0, -2.5]
    hi = [ 6.0,  6.0,  2.5]
    L, W, H = 12.0, 12.0, 5.0
    T = WALL_THICK
    walls = [
        {"name": "floor",      "pos_flu": [0.0, 0.0, lo[2] - T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "floor"},
        {"name": "ceiling",    "pos_flu": [0.0, 0.0, hi[2] + T / 2], "scale": [L + 2 * T, W + 2 * T, T], "tex": "ceiling"},
        {"name": "left_wall",  "pos_flu": [0.0, hi[1] + T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "goal_wall"},
        {"name": "right_wall", "pos_flu": [0.0, lo[1] - T / 2, 0.0], "scale": [L + 2 * T, T, H + 2 * T], "tex": "wall"},
        {"name": "front_wall", "pos_flu": [hi[0] + T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "wall"},
        {"name": "back_wall",  "pos_flu": [lo[0] - T / 2, 0.0, 0.0], "scale": [T, W + 2 * T, H + 2 * T], "tex": "start_wall"},
    ]
    # Solid inner-corner architectural block (x in [-6, +1.0], y in [-1.0, +6.0]) -> treated as an obstacle for map & collision
    obstacles = [
        {"kind": "corner_wall", "pos_flu": [-2.5, 2.5, 0.0], "scale": [7.0, 7.0, H], "rpy_flu": [0.0, 0.0, 0.0], "tex": "wall"},
    ]
    start_flu = [rng.uniform(-5.0, -4.2), rng.uniform(-4.5, -2.5), rng.uniform(-0.8, 0.8)]
    goal_flu = [rng.uniform(2.5, 4.8), rng.uniform(4.2, 5.1), rng.uniform(-0.8, 0.8)]
    start_yaw_flu = rng.uniform(-0.4, 0.4)  # facing down entry hallway toward the blind corner

    start_arr, goal_arr = np.array(start_flu), np.array(goal_flu)
    attempts = 0
    while len(obstacles) < n_obstacles + 1 and attempts < n_obstacles * 30 + 200:
        attempts += 1
        kind, scale, tex = rng.choice(OBSTACLE_SPECS)
        # Sample inside either entry leg (y < -1.3) or exit leg (x > 1.3)
        if rng.random() < 0.55:
            p = [rng.uniform(-2.8, 5.2), rng.uniform(-5.4, -1.4), rng.uniform(-1.8, 1.8)]
        else:
            p = [rng.uniform(1.5, 5.4), rng.uniform(-1.0, 3.6), rng.uniform(-1.8, 1.8)]
        half_r = 0.5 * math.sqrt(scale[0] ** 2 + scale[1] ** 2 + scale[2] ** 2)
        if np.linalg.norm(np.array(p) - start_arr) < 1.6 + half_r or np.linalg.norm(np.array(p) - goal_arr) < 1.3 + half_r:
            continue
        rpy = [rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)]
        obstacles.append({"kind": kind, "pos_flu": p, "scale": list(scale), "rpy_flu": rpy, "tex": tex})

    return {
        "preset": "l_turn",
        "seed": seed,
        "n_obstacles": n_obstacles,
        "ceiling": True,
        "bounds_min": lo,
        "bounds_max": hi,
        "origin_ned": [102.0, 0.0, -1.5],
        "start_flu": start_flu,
        "start_yaw_flu": start_yaw_flu,
        "goal_flu": goal_flu,
        "walls": walls,
        "obstacles": obstacles,
        "max_steps": 260,  # 26.0 s budget for ~15 m L-turn route
    }


def make_dynamic_corridor(seed: int, n_static: int = 18, n_moving: int = 10) -> Dict:
    """Dynamic-obstacle stress test: enclosed 12 x 8 x 6 m corridor with static + smoothly moving obstacles.

    Each moving obstacle oscillates sinusoidally along a lateral/vertical axis at 0.5-0.9 m/s, testing
    whether policies handle changing geometry (exposing ghost-trail buildup in static occupancy maps).
    """
    rng = random.Random(seed)
    ep = make_corridor_episode(seed=seed, n_obstacles=n_static, ceiling=True, panels=0, randomize_bounds=False)
    ep["preset"] = "dynamic"
    lo, hi = ep["bounds_min"], ep["bounds_max"]
    start_arr, goal_arr = np.array(ep["start_flu"]), np.array(ep["goal_flu"])

    moving = []
    for i in range(n_moving):
        kind, scale, tex = rng.choice([
            ("mover_cube",  (0.55, 0.55, 0.55), "obs_coral"),
            ("mover_plate", (0.15, 0.90, 1.20), "obs_hazard"),
            ("mover_rod",   (0.20, 0.20, 2.20), "obs_coral"),
        ])
        cx = rng.uniform(-3.0, 3.8)
        cy = rng.uniform(-1.5, 1.5)
        cz = rng.uniform(-1.4, 1.4)
        # Ensure moving path stays clear of start/goal bubbles
        if abs(cx - start_arr[0]) < 1.5 or abs(cx - goal_arr[0]) < 1.2:
            cx = rng.uniform(-2.0, 2.8)
        amp_y = rng.uniform(1.4, 2.3)
        amp_z = rng.uniform(0.0, 0.6)
        omega = rng.uniform(0.45, 0.85)  # rad/s -> peak speed ~0.7-1.5 m/s
        phase = rng.uniform(0.0, 2.0 * math.pi)
        moving.append({
            "kind": kind,
            "pos_flu": [cx, cy + amp_y * math.sin(phase), cz + amp_z * math.cos(phase)],
            "center_flu": [cx, cy, cz],
            "amp_flu": [0.0, amp_y, amp_z],
            "omega": omega,
            "phase": phase,
            "scale": list(scale),
            "rpy_flu": [0.0, 0.0, rng.uniform(-0.4, 0.4)],
            "tex": tex,
        })
    ep["moving_obstacles"] = moving
    ep["n_obstacles"] = len(ep["obstacles"]) + len(moving)
    return ep


def make_outdoor_corridor(seed: int, n_obstacles: int = 30) -> Dict:
    """Open-sky outdoor OOD stress test: NO ceiling and NO side walls — only floor + 3D obstacles."""
    ep = make_corridor_episode(seed=seed, n_obstacles=n_obstacles, ceiling=False, panels=0, randomize_bounds=False)
    ep["preset"] = "outdoor"
    # Keep only the floor (remove all 4 enclosing walls)
    ep["walls"] = [w for w in ep["walls"] if w["name"] == "floor"]
    return ep


def update_moving_obstacles(client: airsim.MultirotorClient, ep: Dict, moving_actors: List[str], t_sim: float):
    """Deterministically advance all moving obstacle poses to time t_sim."""
    movers = ep.get("moving_obstacles", [])
    if not movers or not moving_actors:
        return
    origin = np.asarray(ep["origin_ned"], dtype=np.float64)
    lo, hi = ep["bounds_min"], ep["bounds_max"]
    for actor, m in zip(moving_actors, movers):
        c = m["center_flu"]
        a = m["amp_flu"]
        p_flu = [
            float(np.clip(c[0] + a[0] * math.sin(m["omega"] * t_sim + m["phase"]), lo[0] + 0.5, hi[0] - 0.5)),
            float(np.clip(c[1] + a[1] * math.sin(m["omega"] * t_sim + m["phase"]), lo[1] + 0.5, hi[1] - 0.5)),
            float(np.clip(c[2] + a[2] * math.cos(m["omega"] * t_sim + m["phase"]), lo[2] + 0.5, hi[2] - 0.5)),
        ]
        m["pos_flu"] = p_flu
        p_ned = arena_flu_to_ned_pos(p_flu, origin)
        q_ned = flu_euler_to_airsim_quat(*m["rpy_flu"])
        client.simSetObjectPose(
            actor,
            Pose(Vector3r(float(p_ned[0]), float(p_ned[1]), float(p_ned[2])), q_ned),
            teleport=True,
        )


# ---------------------------------------------------------------------------- AirSim Spawning
def clear_arena(client: airsim.MultirotorClient):
    for name in client.simListSceneObjects("ntnu_arena_.*"):
        client.simDestroyObject(name)
    client.simFlushPersistentMarkers()


def spawn_arena(client: airsim.MultirotorClient, ep: Dict, textured: bool = True) -> List[str]:
    """Spawn the enclosed corridor + obstacles in AirSim with unique per-episode actor names (Gotcha G4)."""
    clear_arena(client)
    tex_map = ensure_textures() if textured else {}
    origin = np.asarray(ep["origin_ned"], dtype=np.float64)
    gen = f"{int(time.time() * 1000) % 10**9:09d}"
    spawned = []

    # 1. Spawn walls, floor, ceiling
    for i, w in enumerate(ep["walls"]):
        actor = f"ntnu_arena_{gen}_wall_{i:02d}_{w['name']}"
        p_ned = arena_flu_to_ned_pos(w["pos_flu"], origin)
        sx, sy, sz = w["scale"]
        client.simSpawnObject(
            actor, "Cube", Pose(Vector3r(float(p_ned[0]), float(p_ned[1]), float(p_ned[2])), Quaternionr(0, 0, 0, 1)),
            Vector3r(float(sx), float(sy), float(sz)), physics_enabled=False,
        )
        if textured and w["tex"] in tex_map:
            client.simSetObjectMaterialFromTexture(actor, tex_map[w["tex"]])
        spawned.append(actor)

    # 2. Spawn static obstacles with exact 3D poses
    for i, o in enumerate(ep["obstacles"]):
        actor = f"ntnu_arena_{gen}_obs_{i:03d}_{o['kind']}"
        p_ned = arena_flu_to_ned_pos(o["pos_flu"], origin)
        q_ned = flu_euler_to_airsim_quat(*o["rpy_flu"])
        sx, sy, sz = o["scale"]
        client.simSpawnObject(
            actor, "Cube", Pose(Vector3r(float(p_ned[0]), float(p_ned[1]), float(p_ned[2])), q_ned),
            Vector3r(float(sx), float(sy), float(sz)), physics_enabled=False,
        )
        if textured and o["tex"] in tex_map:
            client.simSetObjectMaterialFromTexture(actor, tex_map[o["tex"]])
        spawned.append(actor)

    # 3. Spawn moving obstacles (if any) and store actor names on episode dict for deterministic stepping
    moving_actors = []
    for i, m in enumerate(ep.get("moving_obstacles", [])):
        actor = f"ntnu_arena_{gen}_mov_{i:03d}_{m['kind']}"
        p_ned = arena_flu_to_ned_pos(m["pos_flu"], origin)
        q_ned = flu_euler_to_airsim_quat(*m["rpy_flu"])
        sx, sy, sz = m["scale"]
        client.simSpawnObject(
            actor, "Cube", Pose(Vector3r(float(p_ned[0]), float(p_ned[1]), float(p_ned[2])), q_ned),
            Vector3r(float(sx), float(sy), float(sz)), physics_enabled=False,
        )
        if textured and m["tex"] in tex_map:
            client.simSetObjectMaterialFromTexture(actor, tex_map[m["tex"]])
        spawned.append(actor)
        moving_actors.append(actor)
    ep["_moving_actors"] = moving_actors

    return spawned


def obstacle_footprints_at_z(ep: Dict, z_flu: float, half_band: float = 0.55) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Compute approximate 2D XY bounding polygons of obstacles near z_flu vs above/below, for the top-down map."""
    in_band, other = [], []
    corners_unit = np.array([
        [-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5],
        [ 0.5, -0.5, -0.5], [ 0.5, -0.5, 0.5], [ 0.5, 0.5, -0.5], [ 0.5, 0.5, 0.5],
    ], dtype=np.float64)
    for o in list(ep["obstacles"]) + list(ep.get("moving_obstacles", [])):
        R = euler_xyz_to_rotmat(*o["rpy_flu"])
        sc = np.asarray(o["scale"], dtype=np.float64)
        p = np.asarray(o["pos_flu"], dtype=np.float64)
        pts = (corners_unit * sc[None, :]) @ R.T + p[None, :]
        z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
        # Convex hull in XY
        hull = cv2.convexHull(pts[:, :2].astype(np.float32)).reshape(-1, 2)
        if z_max >= z_flu - half_band and z_min <= z_flu + half_band:
            in_band.append(hull)
        else:
            other.append(hull)
    return in_band, other
