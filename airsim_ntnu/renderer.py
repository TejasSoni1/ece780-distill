"""Presentation-grade 1080p multi-panel HUD renderer, AR 3D overlay projector, and split-screen MP4 composer.

Renders:
  - 3D projected AR overlays (goal sphere/ring, trajectory ribbon, actuated camera FOV frustum) onto the
    Unreal Engine chase RGB feed — purely in 2D post-processing so AirSim's depth sensor stays 100% clean.
  - Single-policy 1920x1080 HUD (Unreal chase view | actuated FPV | depth & perception input | top-down
    tactical occupancy map | compute & telemetry card | active-camera sparklines).
  - Side-by-side Teacher vs Distilled Student synchronized comparison video on identical corridors.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from airsim_ntnu.arena import obstacle_footprints_at_z
from airsim_ntnu.frames import CAM_HFOV_DEG, CAM_MOUNT_FLU, CAM_PITCH_LIMIT, CAM_YAW_LIMIT, euler_xyz_to_rotmat
from airsim_ntnu.occupancy_map import BOX_MAX, BOX_MIN, OccupancyMapper

# Dark studio palette (BGR)
BG = (18, 20, 25)
CARD = (28, 31, 38)
BORDER = (52, 58, 70)
TEXT_HI = (242, 245, 250)
TEXT_MID = (175, 182, 195)
TEXT_DIM = (115, 122, 136)
GREEN = (90, 225, 110)
RED = (75, 75, 245)
AMBER = (45, 190, 250)
CYAN = (235, 205, 60)

POLICY_META = {
    "teacher":         {"title": "NTNU RL Teacher (Active+Grid+n_t)",    "params": "2.40M", "macs": "382 MMAC", "grid": "21x21x21 Grid + DCE", "color": (255, 175, 45)},
    "teacher_med":     {"title": "NTNU RL Teacher + 3x3 Median",         "params": "2.40M", "macs": "382 MMAC", "grid": "21x21x21 Grid + Med", "color": (255, 195, 85)},
    "dagger_r4":       {"title": "Distilled Student (DAgger r4)",        "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (12x16 Depth)", "color": (85, 225, 105)},
    "dagger_r4_med":   {"title": "DAgger-r4 + 3x3 Median",               "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (Med+12x16)", "color": (110, 235, 130)},
    "dagger_r4_nogru": {"title": "Ablation: Student Memoryless (h=0)",   "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid / No GRU", "color": (210, 110, 235)},
    "dagger_r4_ema":   {"title": "Ablation: Student + Action EMA (0.5)", "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid + EMA Smooth", "color": (180, 230, 60)},
    "bc":              {"title": "Distilled Student (BC Baseline)",      "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (12x16 Depth)", "color": (55, 155, 255)},
    "student_dp":      {"title": "DiffPhys-Finetuned Student",           "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (DiffPhys FT)", "color": (240, 210, 45)},
    "student_dp_robust":      {"title": "DiffPhys Student + 3x3 Median",        "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (DP + Med)", "color": (245, 225, 95)},
    "student_film_dp":        {"title": "FiLM + DiffPhys Student (+576p)",      "params": "516k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (FiLM + DP)", "color": (80, 240, 180)},
    "student_film_dp_robust": {"title": "FiLM + DiffPhys + Median Filter",      "params": "516k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (FiLM+DP+Med)", "color": (120, 255, 220)},
    "teacher_passive":        {"title": "Ablation: Teacher Fixed Camera (0,0)", "params": "2.40M", "macs": "382 MMAC",              "grid": "21x21x21 Grid (Passive)", "color": (180, 140, 60)},
    "dagger_r4_passive":      {"title": "Ablation: DAgger-r4 Fixed Cam (0,0)",  "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (Passive)", "color": (120, 180, 120)},
    "student_film_dp_passive":{"title": "Ablation: FiLM+DP Fixed Cam (0,0)",    "params": "516k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (Passive)", "color": (100, 190, 160)},
    "student_dp_brake":       {"title": "DiffPhys + Adaptive Brake (515k)",     "params": "515k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (DP+Med+Brake)", "color": (255, 220, 80)},
    "student_film_dp_brake":  {"title": "FiLM+DP + Adaptive Brake (516k)",      "params": "516k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (FiLM+Med+Brake)", "color": (90, 255, 190)},
    "student_v2_film1ch":     {"title": "v2 FiLM-1ch + DiffPhys + Med",         "params": "516k",  "macs": "1.46 MMAC (262x less)", "grid": "No Grid (v2 FiLM 1ch)", "color": (70, 220, 255)},
    "student_v2_film3ch":     {"title": "v2 FiLM-3ch [Max+Avg+dMax] + Med",     "params": "516k",  "macs": "1.48 MMAC (258x less)", "grid": "No Grid (v2 FiLM 3ch)", "color": (140, 255, 110)},
}


# ---------------------------------------------------------------------------- 3D -> 2D AR Projection (FLU)
def project_points_flu(
    pts_flu: np.ndarray,
    cam_pos_flu: np.ndarray,
    cam_R_flu: np.ndarray,
    w: int,
    h: int,
    hfov_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) FLU world points into pixel coordinates (u, v) of a camera with FLU pose (cam_pos, cam_R).
    Returns (uv (N, 2) float, valid (N,) bool where depth > 0.15 m).
    """
    pts = np.asarray(pts_flu, dtype=np.float64).reshape(-1, 3)
    rel = (pts - np.asarray(cam_pos_flu, dtype=np.float64)) @ np.asarray(cam_R_flu, dtype=np.float64)
    # In FLU camera frame: x = forward depth, y = left, z = up
    z_d = rel[:, 0]
    valid = z_d > 0.15
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = fx
    u = (w / 2.0) - fx * (rel[:, 1] / np.where(valid, z_d, 1.0))
    v = (h / 2.0) - fy * (rel[:, 2] / np.where(valid, z_d, 1.0))
    return np.stack([u, v], axis=-1), valid


def draw_ar_chase_overlay(
    img_bgr: np.ndarray,
    cam_pos_flu: np.ndarray,
    cam_R_flu: np.ndarray,
    hfov_deg: float,
    goal_flu: np.ndarray,
    traj_flu: List[np.ndarray],
    drone_pos_flu: np.ndarray,
    drone_R_flu: np.ndarray,
    cam_R_local_flu: np.ndarray,
    policy_color: Tuple[int, int, int],
    t_sim: float,
) -> np.ndarray:
    """Draw 3D AR goal rings, glowing trajectory ribbon, and active camera FOV cone on the Unreal chase image."""
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # 1. Trajectory ribbon (3D polyline)
    if len(traj_flu) >= 2:
        pts = np.asarray(traj_flu, dtype=np.float64)
        uv, valid = project_points_flu(pts, cam_pos_flu, cam_R_flu, w, h, hfov_deg)
        for i in range(len(uv) - 1):
            if valid[i] and valid[i + 1]:
                p0 = (int(uv[i, 0]), int(uv[i, 1]))
                p1 = (int(uv[i + 1, 0]), int(uv[i + 1, 1]))
                if -w < p0[0] < 2 * w and -h < p0[1] < 2 * h:
                    cv2.line(out, p0, p1, (15, 15, 15), 5, cv2.LINE_AA)
                    cv2.line(out, p0, p1, policy_color, 3, cv2.LINE_AA)

    # 2. Actuated camera FOV wireframe frustum from drone camera mount (1.4 m reach)
    c_pos = drone_pos_flu + drone_R_flu @ CAM_MOUNT_FLU
    c_R = drone_R_flu @ cam_R_local_flu
    reach = 1.45
    tx = math.tan(math.radians(CAM_HFOV_DEG) / 2.0)
    ty = tx * (135.0 / 240.0)
    corners_cam = np.array([
        [0.0, 0.0, 0.0],
        [reach,  reach * tx,  reach * ty],
        [reach, -reach * tx,  reach * ty],
        [reach, -reach * tx, -reach * ty],
        [reach,  reach * tx, -reach * ty],
    ], dtype=np.float64)
    corners_w = c_pos[None, :] + corners_cam @ c_R.T
    f_uv, f_val = project_points_flu(corners_w, cam_pos_flu, cam_R_flu, w, h, hfov_deg)
    if np.all(f_val):
        pts_i = np.round(f_uv).astype(np.int32)
        overlay = out.copy()
        for tri in ((0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)):
            cv2.fillConvexPoly(overlay, pts_i[list(tri)], (40, 175, 255), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.14, out, 0.86, 0.0, out)
        for a, b in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)):
            cv2.line(out, tuple(pts_i[a]), tuple(pts_i[b]), (55, 195, 255), 1, cv2.LINE_AA)

    # 3. 3D Goal Beacon: 1.0 m radius success sphere (horizontal + vertical rings + center dot)
    ang = np.linspace(0.0, 2.0 * math.pi, 37)
    r_pulse = 1.0 * (0.97 + 0.04 * math.sin(t_sim * 5.0))
    ring_xy = goal_flu[None, :] + np.stack([r_pulse * np.cos(ang), r_pulse * np.sin(ang), np.zeros_like(ang)], axis=-1)
    ring_yz = goal_flu[None, :] + np.stack([np.zeros_like(ang), r_pulse * np.cos(ang), r_pulse * np.sin(ang)], axis=-1)
    for ring, col, th in ((ring_xy, GREEN, 2), (ring_yz, (120, 245, 175), 2)):
        ruv, rval = project_points_flu(ring, cam_pos_flu, cam_R_flu, w, h, hfov_deg)
        for i in range(len(ruv) - 1):
            if rval[i] and rval[i + 1]:
                cv2.line(out, (int(ruv[i, 0]), int(ruv[i, 1])), (int(ruv[i + 1, 0]), int(ruv[i + 1, 1])), col, th, cv2.LINE_AA)
    guv, gval = project_points_flu(goal_flu[None, :], cam_pos_flu, cam_R_flu, w, h, hfov_deg)
    if gval[0]:
        gx, gy = int(guv[0, 0]), int(guv[0, 1])
        if 10 < gx < w - 10 and 10 < gy < h - 10:
            cv2.circle(out, (gx, gy), 7, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(out, (gx, gy), 5, GREEN, -1, cv2.LINE_AA)
            cv2.putText(out, "GOAL (1.0m)", (gx + 10, gy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, "GOAL (1.0m)", (gx + 10, gy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------- Top-Down Tactical Map
def render_topdown_map(
    ep: Dict,
    mapper: OccupancyMapper,
    traj_flu: List[np.ndarray],
    drone_pos_flu: np.ndarray,
    drone_yaw_flu: float,
    cam_yaw_flu: float,
    policy_color: Tuple[int, int, int],
    w: int = 620,
    h: int = 330,
) -> np.ndarray:
    canvas = np.full((h, w, 3), (22, 25, 32), np.uint8)
    lo = ep["bounds_min"]
    hi = ep["bounds_max"]
    pad = 26
    bx0, bx1 = min(lo[0], float(mapper.box_min[0])) - 0.3, max(hi[0], float(mapper.box_max[0])) + 0.3
    by0, by1 = min(lo[1], float(mapper.box_min[1])) - 0.3, max(hi[1], float(mapper.box_max[1])) + 0.3
    sx = (w - 2 * pad) / (bx1 - bx0)
    sy = (h - 2 * pad) / (by1 - by0)
    sc = min(sx, sy)
    ox = (w - sc * (bx1 - bx0)) / 2.0
    oy = (h - sc * (by1 - by0)) / 2.0

    def w2p(x, y):
        # +x right, +y up (standard top-down FLU view)
        return (int(round(ox + (x - bx0) * sc)), int(round(h - (oy + (y - by0) * sc))))

    # 1. Explored occupancy grid slice near drone z
    sl = mapper.topdown_slice(float(drone_pos_flu[2]), half_band=0.45)
    p_tl = w2p(float(mapper.box_min[0]), float(mapper.box_max[1]))
    p_br = w2p(float(mapper.box_max[0]), float(mapper.box_min[1]))
    gw, gh = max(1, p_br[0] - p_tl[0]), max(1, p_br[1] - p_tl[1])
    # sl[ix, iy]: x increases right (col), y increases up (row inverted)
    vis = np.full((sl.shape[1], sl.shape[0], 3), (26, 29, 36), np.uint8)
    sl_t = sl.T[::-1, :]  # (81, 121), row 0 = y_max
    vis[sl_t == 1] = (92, 74, 52)   # explored free space (cool slate-blue in BGR)
    vis[sl_t == 2] = (75, 85, 235)  # explored occupied voxels (coral-red in BGR)
    vis_rs = cv2.resize(vis, (gw, gh), interpolation=cv2.INTER_NEAREST)
    canvas[p_tl[1]:p_tl[1] + gh, p_tl[0]:p_tl[0] + gw] = vis_rs

    # 2. Corridor boundary box
    c_tl = w2p(lo[0], hi[1])
    c_br = w2p(hi[0], lo[1])
    cv2.rectangle(canvas, c_tl, c_br, (130, 140, 155), 2, cv2.LINE_AA)

    # 3. Ground-truth obstacle footprints
    in_band, other = obstacle_footprints_at_z(ep, float(drone_pos_flu[2]), half_band=0.55)
    for hull in other:
        pts = np.array([w2p(pt[0], pt[1]) for pt in hull], np.int32)
        cv2.fillConvexPoly(canvas, pts, (58, 62, 70), cv2.LINE_AA)
    for hull in in_band:
        pts = np.array([w2p(pt[0], pt[1]) for pt in hull], np.int32)
        cv2.fillConvexPoly(canvas, pts, (45, 125, 210), cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, (80, 175, 250), 1, cv2.LINE_AA)

    # 4. Start & Goal (1.0 m radius circle)
    sp = w2p(ep["start_flu"][0], ep["start_flu"][1])
    gp = w2p(ep["goal_flu"][0], ep["goal_flu"][1])
    cv2.circle(canvas, sp, 5, (235, 195, 70), -1, cv2.LINE_AA)
    cv2.circle(canvas, gp, int(round(1.0 * sc)), GREEN, 2, cv2.LINE_AA)
    cv2.circle(canvas, gp, 5, GREEN, -1, cv2.LINE_AA)

    # 5. Actuated Camera FOV cone
    cx_w, cy_w = float(drone_pos_flu[0]), float(drone_pos_flu[1])
    cam_world_yaw = drone_yaw_flu + cam_yaw_flu
    cone_r = 2.6
    half_fov = math.radians(CAM_HFOV_DEG) / 2.0
    fov_pts = np.array([
        w2p(cx_w, cy_w),
        w2p(cx_w + cone_r * math.cos(cam_world_yaw - half_fov), cy_w + cone_r * math.sin(cam_world_yaw - half_fov)),
        w2p(cx_w + cone_r * math.cos(cam_world_yaw + half_fov), cy_w + cone_r * math.sin(cam_world_yaw + half_fov)),
    ], np.int32)
    ov = canvas.copy()
    cv2.fillConvexPoly(ov, fov_pts, (45, 180, 255), cv2.LINE_AA)
    cv2.addWeighted(ov, 0.25, canvas, 0.75, 0.0, canvas)
    cv2.polylines(canvas, [fov_pts], True, (65, 200, 255), 1, cv2.LINE_AA)

    # 6. Trajectory trail
    if len(traj_flu) >= 2:
        t_pts = np.array([w2p(p[0], p[1]) for p in traj_flu], np.int32)
        cv2.polylines(canvas, [t_pts], False, policy_color, 2, cv2.LINE_AA)

    # 7. Drone triangle marker
    L = 0.42
    tri = np.array([
        w2p(cx_w + L * math.cos(drone_yaw_flu), cy_w + L * math.sin(drone_yaw_flu)),
        w2p(cx_w + 0.55 * L * math.cos(drone_yaw_flu + 2.4), cy_w + 0.55 * L * math.sin(drone_yaw_flu + 2.4)),
        w2p(cx_w + 0.55 * L * math.cos(drone_yaw_flu - 2.4), cy_w + 0.55 * L * math.sin(drone_yaw_flu - 2.4)),
    ], np.int32)
    cv2.fillConvexPoly(canvas, tri, policy_color, cv2.LINE_AA)
    cv2.polylines(canvas, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

    # Legend strip
    cv2.putText(canvas, "TOP-DOWN TACTICAL MAP  (orange=obstacles@z, slate=explored, cone=actuated FOV)",
                (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MID, 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------- Perception Panels
def render_depth_panel(depth_m: np.ndarray, w: int, h: int) -> np.ndarray:
    d = np.clip(np.where(np.isfinite(depth_m), depth_m, 10.0), 0.2, 10.0)
    norm = 1.0 - (d - 0.2) / 9.8
    vis = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.resize(vis, (w, h), interpolation=cv2.INTER_LINEAR)


def render_student_depth_panel(stu_12x16: np.ndarray, w: int, h: int) -> np.ndarray:
    vis = cv2.applyColorMap((np.clip(stu_12x16, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_MAGMA)
    out = cv2.resize(vis, (w, h), interpolation=cv2.INTER_NEAREST)
    # Crisp cell grid overlay so the audience sees it is literally 12x16 pixels!
    for r in range(1, 12):
        y = int(round(r * h / 12.0))
        cv2.line(out, (0, y), (w, y), (35, 35, 42), 1)
    for c in range(1, 16):
        x = int(round(c * w / 16.0))
        cv2.line(out, (x, 0), (x, h), (35, 35, 42), 1)
    return out


def render_local_grid_panel(local_grid: Optional[np.ndarray], w: int, h: int) -> np.ndarray:
    canvas = np.full((h, w, 3), (24, 27, 34), np.uint8)
    if local_grid is None:
        return canvas
    # Center XY slice (z=10, +-1 band max) of 21x21x21 body-frame grid: +x forward (up), +y left (left)
    sl = local_grid[:, :, 9:12].max(axis=2)  # (21, 21) [ix, iy]
    # Rotate so +x (forward) points UP on screen and +y (left) points LEFT:
    # row = 20 - ix (top = front), col = 20 - iy (left = +y left)
    grid_img = np.full((21, 21, 3), (28, 32, 40), np.uint8)
    sl_rot = sl[::-1, ::-1]
    grid_img[sl_rot == 1] = (128, 105, 72)   # free (cool teal-slate BGR)
    grid_img[sl_rot == 2] = (75, 95, 245)    # occupied (vivid coral-red BGR)
    side = min(w - 16, h - 16)
    sq = cv2.resize(grid_img, (side, side), interpolation=cv2.INTER_NEAREST)
    for k in range(1, 21):
        p = int(round(k * side / 21.0))
        cv2.line(sq, (p, 0), (p, side), (40, 44, 52), 1)
        cv2.line(sq, (0, p), (side, p), (40, 44, 52), 1)
    # Drone center arrow pointing up (+x forward)
    mid = side // 2
    cv2.arrowedLine(sq, (mid, mid + 9), (mid, mid - 9), (255, 220, 80), 2, cv2.LINE_AA, tipLength=0.45)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    canvas[y0:y0 + side, x0:x0 + side] = sq
    return canvas


def draw_panel_badge(canvas: np.ndarray, x: int, y: int, text: str, color=TEXT_HI):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.rectangle(canvas, (x, y), (x + tw + 14, y + th + 12), (12, 14, 18), -1)
    cv2.putText(canvas, text, (x + 7, y + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------- Full 1080p Single-Policy Frame
def compose_hud_frame(
    policy_key: str,
    ep: Dict,
    chase_ar: np.ndarray,
    fpv_rgb: np.ndarray,
    depth_m: np.ndarray,
    extras: Dict,
    mapper: OccupancyMapper,
    traj_flu: List[np.ndarray],
    drone_pos_flu: np.ndarray,
    drone_yaw_flu: float,
    cam_pitch: float,
    cam_yaw: float,
    speed: float,
    dist_goal: float,
    explo_pct: float,
    t_sim: float,
    a_phys: np.ndarray,
    history_cam: List[Tuple[float, float, float]],
    outcome: Optional[str] = None,
    w: int = 1920,
    h: int = 1080,
) -> np.ndarray:
    canvas = np.full((h, w, 3), BG, np.uint8)
    meta = POLICY_META[policy_key]
    pcol = meta["color"]

    # Header bar (0..54)
    cv2.rectangle(canvas, (0, 0), (w, 54), CARD, -1)
    cv2.rectangle(canvas, (0, 0), (8, 54), pcol, -1)
    cv2.putText(canvas, meta["title"], (22, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.92, pcol, 2, cv2.LINE_AA)
    sub = (f"Arena: {ep['preset']}  |  Obstacles: {ep['n_obstacles']}  |  Seed: {ep['seed']}  |  "
           f"Params: {meta['params']}  |  {meta['macs']}")
    cv2.putText(canvas, sub, (640, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_MID, 1, cv2.LINE_AA)

    # 1. Hero Chase Panel (16, 66, 1216 x 684)
    cx, cy, cw, ch = 16, 66, 1216, 684
    canvas[cy:cy + ch, cx:cx + cw] = cv2.resize(chase_ar, (cw, ch), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(canvas, (cx, cy), (cx + cw, cy + ch), BORDER, 1)
    draw_panel_badge(canvas, cx + 8, cy + 8, "UNREAL ENGINE 3D CHASE VIEW  (AR goal + trajectory + active camera frustum)")

    if outcome is not None:
        ocol = GREEN if outcome == "success" else RED if outcome == "crash" else AMBER
        label = outcome.upper()
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 2.4, 5)
        tx = cx + (cw - tw) // 2
        ty = cy + ch // 2 + th // 2
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 0, 0), 10, cv2.LINE_AA)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2.4, ocol, 5, cv2.LINE_AA)

    # 2. Actuated Onboard FPV RGB (1248, 66, 656 x 369)
    fx, fy, fw, fh = 1248, 66, 656, 369
    fpv_vis = cv2.resize(fpv_rgb, (fw, fh), interpolation=cv2.INTER_LINEAR)
    # Crosshair showing active gimbal pitch/yaw
    cv2.line(fpv_vis, (fw // 2 - 14, fh // 2), (fw // 2 + 14, fh // 2), (240, 240, 240), 1, cv2.LINE_AA)
    cv2.line(fpv_vis, (fw // 2, fh // 2 - 14), (fw // 2, fh // 2 + 14), (240, 240, 240), 1, cv2.LINE_AA)
    canvas[fy:fy + fh, fx:fx + fw] = fpv_vis
    cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), BORDER, 1)
    draw_panel_badge(canvas, fx + 8, fy + 8,
                     f"ACTUATED FPV CAMERA (87 deg)   pitch {math.degrees(cam_pitch):+5.1f} deg | yaw {math.degrees(cam_yaw):+5.1f} deg",
                     CYAN)

    # 3. Perception Strip (1248, 449, 656 x 301) -> DepthPlanar (322 x 301) + Policy Input (322 x 301)
    px, py, pw, ph = 1248, 449, 322, 301
    canvas[py:py + ph, px:px + pw] = render_depth_panel(depth_m, pw, ph)
    cv2.rectangle(canvas, (px, py), (px + pw, py + ph), BORDER, 1)
    draw_panel_badge(canvas, px + 6, py + 6, "DEPTH PLANAR 240x135 (0.2-10m)")

    qx = px + pw + 12
    if "student_depth" in extras:
        canvas[py:py + ph, qx:qx + pw] = render_student_depth_panel(extras["student_depth"], pw, ph)
        draw_panel_badge(canvas, qx + 6, py + 6, "STUDENT INPUT: 12x16 INV-DEPTH", GREEN)
    else:
        canvas[py:py + ph, qx:qx + pw] = render_local_grid_panel(extras.get("local_grid"), pw, ph)
        draw_panel_badge(canvas, qx + 6, py + 6, "TEACHER: 21x21x21 LOCAL GRID", pcol)
    cv2.rectangle(canvas, (qx, py), (qx + pw, py + ph), BORDER, 1)

    # 4. Bottom Strip (y = 764..1064, h = 300)
    by, bh = 764, 300
    # 4a. Top-down tactical map (16, 764, 620 x 300)
    td = render_topdown_map(ep, mapper, traj_flu, drone_pos_flu, drone_yaw_flu, cam_yaw, pcol, w=620, h=bh)
    canvas[by:by + bh, 16:636] = td
    cv2.rectangle(canvas, (16, by), (636, by + bh), BORDER, 1)

    # 4b. Telemetry & Compute Card (652, 764, 600 x 300)
    tx0, tw0 = 652, 600
    cv2.rectangle(canvas, (tx0, by), (tx0 + tw0, by + bh), CARD, -1)
    cv2.rectangle(canvas, (tx0, by), (tx0 + tw0, by + bh), BORDER, 1)
    cv2.putText(canvas, "LIVE FLIGHT TELEMETRY & COMPUTE", (tx0 + 16, by + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_HI, 1, cv2.LINE_AA)
    t_ms = extras.get("timing_ms", {}).get("total", 0.0)
    t_max = ep.get("max_steps", 150) * 0.1
    rows = [
        (f"Time:  {t_sim:5.1f} / {t_max:4.1f} s", f"Speed:  {speed:4.2f} m/s"),
        (f"To Goal:  {dist_goal:4.2f} m",       f"Explored:  {explo_pct:4.1f} %"),
        (f"CPU Step:  {t_ms:5.2f} ms",          f"Stack:  {meta['grid']}"),
    ]
    for r_i, (left_s, right_s) in enumerate(rows):
        yy = by + 62 + r_i * 30
        cv2.putText(canvas, left_s, (tx0 + 18, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.52, TEXT_HI, 1, cv2.LINE_AA)
        cv2.putText(canvas, right_s, (tx0 + 300, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.50, CYAN if r_i == 1 else TEXT_MID, 1, cv2.LINE_AA)

    # Action bars (vx, vy, vz, yaw_r, cam_p, cam_y)
    labels = ["vx (m/s)", "vy (m/s)", "vz (m/s)", "yaw_r", "cam_p", "cam_y"]
    scales = [1.0, 1.0, 1.0, 1.0, CAM_PITCH_LIMIT, CAM_YAW_LIMIT]
    for idx, (lab, sc) in enumerate(zip(labels, scales)):
        yy = by + 162 + idx * 21
        val = float(a_phys[idx])
        frac = float(np.clip(val / sc, -1.0, 1.0))
        cv2.putText(canvas, f"{lab:8s}", (tx0 + 18, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MID, 1, cv2.LINE_AA)
        bx_mid, bw_half = tx0 + 275, 165
        cv2.rectangle(canvas, (bx_mid - bw_half, yy), (bx_mid + bw_half, yy + 13), (38, 42, 52), -1)
        cv2.line(canvas, (bx_mid, yy), (bx_mid, yy + 13), (105, 112, 128), 1)
        x_end = int(round(bx_mid + frac * bw_half))
        bcol = CYAN if idx >= 4 else pcol
        cv2.rectangle(canvas, (min(bx_mid, x_end), yy + 1), (max(bx_mid, x_end), yy + 12), bcol, -1)
        cv2.putText(canvas, f"{val:+5.2f}", (bx_mid + bw_half + 10, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_HI, 1, cv2.LINE_AA)

    # 4c. Active Camera & Progress Sparklines (1268, 764, 636 x 300)
    sx0, sw0 = 1268, 636
    cv2.rectangle(canvas, (sx0, by), (sx0 + sw0, by + bh), CARD, -1)
    cv2.rectangle(canvas, (sx0, by), (sx0 + sw0, by + bh), BORDER, 1)
    cv2.putText(canvas, "ACTIVE PERCEPTION: CAMERA GIMBAL ANGLES & GOAL PROGRESS",
                (sx0 + 16, by + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_HI, 1, cv2.LINE_AA)
    gx0, gy0, gw0, gh0 = sx0 + 52, by + 48, sw0 - 74, 110
    cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw0, gy0 + gh0), (20, 22, 28), -1)
    cv2.line(canvas, (gx0, gy0 + gh0 // 2), (gx0 + gw0, gy0 + gh0 // 2), (55, 60, 70), 1)
    cv2.putText(canvas, "+60", (sx0 + 12, gy0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_DIM, 1)
    cv2.putText(canvas, "  0", (sx0 + 12, gy0 + gh0 // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_DIM, 1)
    cv2.putText(canvas, "-60", (sx0 + 12, gy0 + gh0), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_DIM, 1)

    dy0, dh0 = by + 180, 96
    cv2.rectangle(canvas, (gx0, dy0), (gx0 + gw0, dy0 + dh0), (20, 22, 28), -1)
    cv2.putText(canvas, "10m", (sx0 + 12, dy0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_DIM, 1)
    cv2.putText(canvas, " 1m", (sx0 + 12, dy0 + dh0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, GREEN, 1)
    y_1m = int(round(dy0 + dh0 * (1.0 - 1.0 / 11.0)))
    cv2.line(canvas, (gx0, y_1m), (gx0 + gw0, y_1m), (45, 110, 60), 1)

    if len(history_cam) >= 2:
        n_h = len(history_cam)
        max_pts = max(150, ep.get("max_steps", 150))
        max_d = max(11.0, float(np.linalg.norm(np.array(ep["goal_flu"]) - np.array(ep["start_flu"]))) + 1.5)
        p_pts, y_pts, d_pts = [], [], []
        for i, (cp, cy_, dg) in enumerate(history_cam):
            xx = int(round(gx0 + (i / max(1, max_pts - 1)) * gw0))
            yp = int(round(gy0 + gh0 * (0.5 - np.clip(math.degrees(cp) / 130.0, -0.5, 0.5))))
            yy = int(round(gy0 + gh0 * (0.5 - np.clip(math.degrees(cy_) / 130.0, -0.5, 0.5))))
            yd = int(round(dy0 + dh0 * (1.0 - np.clip(dg / max_d, 0.0, 1.0))))
            p_pts.append((xx, yp))
            y_pts.append((xx, yy))
            d_pts.append((xx, yd))
        cv2.polylines(canvas, [np.array(p_pts, np.int32)], False, AMBER, 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(y_pts, np.int32)], False, CYAN, 2, cv2.LINE_AA)
        cv2.polylines(canvas, [np.array(d_pts, np.int32)], False, GREEN, 2, cv2.LINE_AA)

    cv2.putText(canvas, "amber=cam pitch   cyan=cam yaw", (gx0 + 8, gy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MID, 1, cv2.LINE_AA)
    cv2.putText(canvas, "green=distance to goal (m)", (gx0 + 8, dy0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_MID, 1, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------- Split-Screen Comparison Frame
def compose_side_by_side_frame(
    left_frame: np.ndarray,
    right_frame: np.ndarray,
    banner: str = "ECE 780  |  Full RL Teacher (2.40M, 382 MMAC)  vs.  Distilled Student (515k, 1.46 MMAC - 262x Fewer MACs)",
    w: int = 1920,
    h: int = 1080,
) -> np.ndarray:
    """Full-bleed 1920x1080 split-screen recomposing the sub-panels of two 1920x1080 HUD frames with zero letterboxing."""
    canvas = np.full((h, w, 3), BG, np.uint8)
    cv2.rectangle(canvas, (0, 0), (w, 46), CARD, -1)
    cv2.putText(canvas, banner, (24, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.68, TEXT_HI, 2, cv2.LINE_AA)

    def place_side(src: np.ndarray, x0: int):
        cw = 944
        # Header slice from src (0..54, x=0..630)
        hdr = src[0:54, 0:630]
        canvas[52:94, x0:x0 + 490] = cv2.resize(hdr, (490, 42), interpolation=cv2.INTER_AREA)
        # Hero chase view (16..1232, 66..750) -> 944 x 531 (exact 16:9!)
        chase = src[66:750, 16:1232]
        canvas[98:629, x0:x0 + cw] = cv2.resize(chase, (cw, 531), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x0, 98), (x0 + cw, 629), BORDER, 1)
        # Middle strip (y = 637..847, h = 210): FPV (374x210) | Depth (278x210) | Policy Input (278x210)
        fpv = src[66:435, 1248:1904]
        dep = src[449:750, 1248:1570]
        inp = src[449:750, 1582:1904]
        canvas[637:847, x0:x0 + 374] = cv2.resize(fpv, (374, 210), interpolation=cv2.INTER_AREA)
        canvas[637:847, x0 + 381:x0 + 659] = cv2.resize(dep, (278, 210), interpolation=cv2.INTER_AREA)
        canvas[637:847, x0 + 666:x0 + cw] = cv2.resize(inp, (278, 210), interpolation=cv2.INTER_AREA)
        for rx0, rx1 in ((x0, x0 + 374), (x0 + 381, x0 + 659), (x0 + 666, x0 + cw)):
            cv2.rectangle(canvas, (rx0, 637), (rx1, 847), BORDER, 1)
        # Bottom strip (y = 855..1070, h = 215): Top-down map (444x215) | Telemetry card (492x215)
        td = src[764:1064, 16:636]
        tel = src[764:1064, 652:1252]
        canvas[855:1070, x0:x0 + 444] = cv2.resize(td, (444, 215), interpolation=cv2.INTER_AREA)
        canvas[855:1070, x0 + 452:x0 + cw] = cv2.resize(tel, (492, 215), interpolation=cv2.INTER_AREA)
        cv2.rectangle(canvas, (x0, 855), (x0 + 444, 1070), BORDER, 1)
        cv2.rectangle(canvas, (x0 + 452, 855), (x0 + cw, 1070), BORDER, 1)

    place_side(left_frame, 10)
    place_side(right_frame, 966)
    cv2.line(canvas, (960, 46), (960, h), (75, 82, 96), 2)
    return canvas
