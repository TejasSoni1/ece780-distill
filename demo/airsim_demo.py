#!/usr/bin/env python
"""Interactive AirSim demo of the trained DiffPhysDrone policies (Stage 0 runs A and B).

A random "forest" in the style of the DiffPhysDrone training worlds (vertical poles, floating spheres and boxes,
ground blocks) is spawned on open ground in Microsoft AirSim's Blocks environment. The policy flies from start to
goal using only a 64x48 depth image (max-pooled to 16x12), its velocity, the goal direction and its attitude, exactly
like in training. Each control step is 1/15 s of *simulated* time; the sim is paused while the policy thinks
(lock-step), so results don't depend on how fast this PC is.

Controls (in the "ECE780 policy view" window):
    1 / 2 / 3   select policy: A seed 0 (decayed gradients), A seed 1, B (vanilla BPTT)
    + / -       target speed  +-1 m/s   (training range 3-13 m/s)
    ] / [       obstacle density x1.25 / x0.8
    SPACE       fly the current policy on the current course
    c           compare: fly A then B on the same course (trajectories drawn in AirSim: A blue, B orange)
    n           new random course
    v           toggle recording the policy view to demo/out/*.mp4
    q / ESC     quit

Run (Windows, after starting Blocks with demo/run_demo.ps1):
    demo\\.venv\\Scripts\\python.exe demo\\airsim_demo.py
Control conversion (acceleration setpoint -> roll/pitch/yaw/throttle) follows the authors' AirSim eval.py.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime

import airsim
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from airsim.types import AngleLevelControllerGains, AngleRateControllerGains, PIDGains, Pose, Quaternionr, Vector3r
from torch import nn

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
POLICIES = {
    "A0": ("A seed 0 (decayed gradients)", "checkpoints/diffphys_A_seed0_it50k.pth", (255, 140, 30)),
    "A1": ("A seed 1 (decayed gradients)", "checkpoints/diffphys_A_seed1_it50k.pth", (90, 200, 60)),
    "B": ("B (vanilla BPTT, alpha=0)", "checkpoints/diffphys_B_bptt_seed0_it20k.pth", (30, 140, 255)),
}  # colors are BGR for OpenCV
PLOT_RGBA = {"A0": [0.1, 0.45, 1.0, 1.0], "A1": [0.25, 0.8, 0.25, 1.0], "B": [1.0, 0.55, 0.1, 1.0]}
CAM = "depth_cam"
VEH = "drone"
GROUND_Z = 1.0          # NED z of Blocks' ground plane (Ground_5 actor)
COURSE_X0 = 85.0        # open ground east of Blocks' static geometry (which ends at x = 63 m)
CTL_DT = 1 / 15         # policy rate used in training
HOVER_THR = 0.594       # measured: SimpleFlight default quad hovers at throttle ~0.59 (demo/probe_controls.py)
CHASE_CAM = "chase"     # external camera (airsim_settings.json "ExternalCameras"), display only
CHASE_BACK, CHASE_UP, CHASE_PITCH = 6.0, 2.2, -14.0   # metres behind, metres above, degrees
GOAL_RADIUS = 2.0      # the policy was never trained to stop on a point (target speed just shrinks near the goal)


class DiffPhysModel(nn.Module):
    """Same architecture as DiffPhysDrone model.py (dim_obs=10, dim_action=6)."""

    def __init__(self, dim_obs=10, dim_action=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 2, 2, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3, bias=False), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3, bias=False), nn.LeakyReLU(0.05),
            nn.Flatten(), nn.Linear(128 * 2 * 4, 192, bias=False))
        self.v_proj = nn.Linear(dim_obs, 192)
        self.gru = nn.GRUCell(192, 192)
        self.fc = nn.Linear(192, dim_action, bias=False)
        self.act = nn.LeakyReLU(0.05)

    def forward(self, x, v, hx=None):
        x = self.act(self.stem(x) + self.v_proj(v))
        hx = self.gru(x, hx)
        return self.fc(self.act(hx)), hx


def load_policy(key):
    m = DiffPhysModel().eval()
    m.load_state_dict(torch.load(os.path.join(ROOT, POLICIES[key][1]), map_location="cpu"))
    return m


def quat_to_R_flu(q):
    """AirSim NED quaternion -> body-to-world rotation in the FLU / z-up frame the policy was trained in."""
    w, x, y, z = q.w_val, q.x_val, -q.y_val, -q.z_val
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def ned2flu(v):
    return np.array([v.x_val, -v.y_val, -v.z_val])


# ----------------------------------------------------------------------------------------------------------- course
def make_course(seed, speed, density, alt):
    """Obstacle field in the style of the DiffPhysDrone training worlds (env_cuda.py), in NED metres.
    Length follows training (8 * (v_max - 0.5), clamped); obstacle density ~ training density x `density`."""
    rng = random.Random(seed)
    L = float(np.clip(8 * (speed - 0.5), 30, 100))
    W = 14.0
    x0, x1 = COURSE_X0 + 7, COURSE_X0 + L - 4
    area = (x1 - x0) * 2 * W
    obs = []
    n_poles = int(round(0.022 * area * density))
    n_balls = int(round(0.010 * area * density))
    n_boxes = int(round(0.010 * area * density))
    n_ground = int(round(0.004 * area * density))
    for _ in range(n_poles):   # vertical poles r 0.1-0.45 m (training: 0.05-0.4)
        r = rng.uniform(0.1, 0.45)
        obs.append({"kind": "pole", "asset": "Cylinder", "x": rng.uniform(x0, x1), "y": rng.uniform(-W, W),
                    "z": GROUND_Z - 6, "sx": 2 * r, "sy": 2 * r, "sz": 12, "r": r})
    for _ in range(n_balls):   # spheres r 0.4-0.6 m at 0-5 m height
        r = rng.uniform(0.4, 0.6)
        obs.append({"kind": "ball", "asset": "Sphere", "x": rng.uniform(x0, x1), "y": rng.uniform(-W, W),
                    "z": GROUND_Z - rng.uniform(0.3, 4.0), "sx": 2 * r, "sy": 2 * r, "sz": 2 * r, "r": r})
    for _ in range(n_boxes):   # floating boxes, half-size 0.2-0.5 m
        h = [rng.uniform(0.2, 0.5) for _ in range(3)]
        obs.append({"kind": "box", "asset": "Cube", "x": rng.uniform(x0, x1), "y": rng.uniform(-W, W),
                    "z": GROUND_Z - rng.uniform(0.3, 4.0), "sx": 2 * h[0], "sy": 2 * h[1], "sz": 2 * h[2],
                    "r": max(h[0], h[1])})
    for _ in range(n_ground):  # ground blocks (training: ground voxels up to 3 x 3 x 2 m)
        h = [rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5), rng.uniform(0.2, 1.0)]
        obs.append({"kind": "ground", "asset": "Cube", "x": rng.uniform(x0, x1), "y": rng.uniform(-W, W),
                    "z": GROUND_Z - h[2], "sx": 2 * h[0], "sy": 2 * h[1], "sz": 2 * h[2], "r": max(h[0], h[1])})
    start = [COURSE_X0, rng.uniform(-1.5, 1.5), GROUND_Z - alt]
    goal = [COURSE_X0 + L, rng.uniform(-3, 3), GROUND_Z - alt]
    # keep start/goal bubbles clear
    obs = [o for o in obs if math.hypot(o["x"] - start[0], o["y"] - start[1]) > 4 + o["r"]
           and math.hypot(o["x"] - goal[0], o["y"] - goal[1]) > 2.5 + o["r"]]
    return {"seed": seed, "speed": speed, "density": density, "length": L, "start": start, "goal": goal,
            "obstacles": obs}


def clear_course(c):
    for name in c.simListSceneObjects("ece780_obs_.*"):
        c.simDestroyObject(name)
    c.simFlushPersistentMarkers()


def spawn_course(c, course):
    clear_course(c)
    # Unique names per spawn: UE4 destroys actors lazily, and spawning a name that still exists is a *fatal* error
    # that kills the simulator. Names end in the obstacle index (used by crash_analysis.py).
    gen = f"{int(time.time() * 1000) % 10**9:09d}"
    for i, o in enumerate(course["obstacles"]):
        c.simSpawnObject(f"ece780_obs_{gen}_{i:03d}", o["asset"], Pose(Vector3r(o["x"], o["y"], o["z"])),
                         Vector3r(o["sx"], o["sy"], o["sz"]), physics_enabled=False)
    draw_markers(c, course)


def draw_trails(c, course, runs):
    """Goal/start markers + flown trajectories. NOTE: AirSim renders debug lines into the depth camera too, so this
    must only be called between flights (fly() flushes all markers first) or a later policy would see the trail."""
    c.simFlushPersistentMarkers()
    draw_markers(c, course)
    for r in runs:
        pts = [Vector3r(p[1], p[2], p[3]) for p in r["traj"][::2]]
        if len(pts) > 1:
            c.simPlotLineStrip(pts, PLOT_RGBA[r["policy"]], 12, -1, True)


def draw_markers(c, course):
    g, s = course["goal"], course["start"]
    c.simPlotLineStrip([Vector3r(g[0], g[1], GROUND_Z), Vector3r(g[0], g[1], GROUND_Z - 6)], [1, 0, 0, 1], 25, -1, True)
    ring = [Vector3r(g[0], g[1] + 1.5 * math.cos(a), g[2] + 1.5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)]
    c.simPlotLineStrip(ring, [1, 0, 0, 1], 10, -1, True)
    # start marker: small green cross on the ground (a vertical line would sit right on top of the drone)
    c.simPlotLineStrip([Vector3r(s[0] - 0.6, s[1], GROUND_Z - 0.02), Vector3r(s[0] + 0.6, s[1], GROUND_Z - 0.02)], [0, 1, 0, 1], 8, -1, True)
    c.simPlotLineStrip([Vector3r(s[0], s[1] - 0.6, GROUND_Z - 0.02), Vector3r(s[0], s[1] + 0.6, GROUND_Z - 0.02)], [0, 1, 0, 1], 8, -1, True)


# ---------------------------------------------------------------------------------------------------------- flying
class Flyer:
    def __init__(self, c, args):
        self.c = c
        self.args = args
        self.models = {k: load_policy(k) for k in POLICIES}
        self.writer = None
        self.chase_yaw = None
        self.chase_warned = False

    def setup_vehicle(self, start, yaw):
        c = self.c
        c.simPause(False)
        c.reset()
        time.sleep(0.3)
        c.enableApiControl(True, VEH)
        c.armDisarm(True, VEH)
        # same attitude-controller gains as the authors' AirSim eval (aligned to PX4 defaults)
        c.setAngleRateControllerGains(AngleRateControllerGains(
            roll_gains=PIDGains(0.2, 0.01, 0.001), pitch_gains=PIDGains(0.2, 0.01, 0.001),
            yaw_gains=PIDGains(0.2, 0.01, 0.001)), VEH)
        c.setAngleLevelControllerGains(AngleLevelControllerGains(
            roll_gains=PIDGains(2, 0, 0), pitch_gains=PIDGains(2, 0, 0), yaw_gains=PIDGains(2, 0, 0)), VEH)
        q = Quaternionr(0, 0, math.sin(yaw / 2), math.cos(yaw / 2))
        for _ in range(3):
            c.simSetVehiclePose(Pose(Vector3r(*start), q), ignore_collision=True, vehicle_name=VEH)
            time.sleep(0.05)
        c.moveByVelocityAsync(0, 0, 0, 1.0, vehicle_name=VEH).join()
        c.simSetVehiclePose(Pose(Vector3r(*start), q), ignore_collision=True, vehicle_name=VEH)
        c.moveByVelocityAsync(0, 0, 0, 0.5, vehicle_name=VEH).join()

    def observe(self):
        c = self.c
        resp = c.simGetImages([
            airsim.ImageRequest(CAM, airsim.ImageType.DepthPlanar, True, False),
            airsim.ImageRequest(CAM, airsim.ImageType.Scene, False, False)], VEH)
        depth = airsim.get_pfm_array(resp[0]) if resp[0].image_data_float else np.full((48, 64), 24.0)
        depth = np.asarray(depth, dtype=np.float32).reshape(resp[0].height, resp[0].width)
        rgb = np.frombuffer(resp[1].image_data_uint8, dtype=np.uint8)
        rgb = rgb.reshape(resp[1].height, resp[1].width, 3) if rgb.size else np.zeros((240, 320, 3), np.uint8)
        st = c.getMultirotorState(VEH)
        return depth, rgb, st

    def chase_view(self, st, snap=False):
        """Third-person view from the external camera CHASE_CAM, moved each step to sit behind/above the drone.
        Follows the (smoothed) direction of travel, ignoring roll/pitch, so the view stays level.
        Purely for display: the policy only sees the depth camera."""
        c = self.c
        k = st.kinematics_estimated
        p, v = k.position, k.linear_velocity
        _, _, yaw = airsim.to_eularian_angles(k.orientation)
        if math.hypot(v.x_val, v.y_val) > 1.0:
            yaw = math.atan2(v.y_val, v.x_val)
        if snap or self.chase_yaw is None:
            self.chase_yaw = yaw
        else:  # angle low-pass
            self.chase_yaw += 0.15 * math.atan2(math.sin(yaw - self.chase_yaw), math.cos(yaw - self.chase_yaw))
        cy, sy = math.cos(self.chase_yaw), math.sin(self.chase_yaw)
        cam_p = Vector3r(p.x_val - CHASE_BACK * cy, p.y_val - CHASE_BACK * sy, p.z_val - CHASE_UP)
        try:
            c.simSetCameraPose(CHASE_CAM, Pose(cam_p, airsim.to_quaternion(math.radians(CHASE_PITCH), 0, self.chase_yaw)),
                               external=True)
            r = c.simGetImages([airsim.ImageRequest(CHASE_CAM, airsim.ImageType.Scene, False, False)], external=True)[0]
            img = np.frombuffer(r.image_data_uint8, dtype=np.uint8)
            if img.size:
                return img.reshape(r.height, r.width, 3)
        except Exception as e:  # external cameras missing from settings -> show a placeholder
            if not self.chase_warned:
                print("chase camera unavailable:", e)
                self.chase_warned = True
        return np.zeros((360, 480, 3), np.uint8)

    def fly(self, course, key, ui=None, max_time=None):
        """One episode. Returns a result dict (trajectory, outcome)."""
        c, a = self.c, self.args
        model = self.models[key]
        speed = course["speed"]
        start, goal = np.array(course["start"]), np.array(course["goal"])
        yaw0 = math.atan2(goal[1] - start[1], goal[0] - start[0])
        c.simFlushPersistentMarkers()  # debug lines show up in the depth image -> never fly with markers drawn
        self.setup_vehicle(course["start"], yaw0)
        p_target = ned2flu(Vector3r(*goal))
        if max_time is None:
            max_time = 3.0 * course["length"] / speed + 8
        h = None
        with torch.no_grad():  # warm up GRU on blank input, like the authors' eval
            for _ in range(10):
                _, h = model(torch.zeros(1, 1, 12, 16), torch.zeros(1, 10), h)
        c.simGetCollisionInfo(VEH)
        c.simPause(True)
        t0_ns = c.getMultirotorState(VEH).timestamp
        traj, speeds = [], []
        outcome, t_sim = "timeout", 0.0
        collided_with = ""
        step = 0
        wall0 = time.time()
        while True:
            depth, rgb, st = self.observe()
            k = st.kinematics_estimated
            t_sim = (st.timestamp - t0_ns) / 1e9
            p = ned2flu(k.position)
            v = ned2flu(k.linear_velocity)
            R = quat_to_R_flu(k.orientation)
            traj.append([round(float(t_sim), 3), *[round(float(x), 3) for x in (k.position.x_val, k.position.y_val, k.position.z_val)],
                         round(float(np.linalg.norm(v)), 3)])
            speeds.append(float(np.linalg.norm(v)))
            dist = float(np.linalg.norm(p_target - p))
            col = c.simGetCollisionInfo(VEH)
            if col.has_collided and col.time_stamp > t0_ns + 2e8:
                outcome, collided_with = "crash", col.object_name
            elif dist < GOAL_RADIUS:
                outcome = "goal"
            elif t_sim > max_time:
                outcome = "timeout"
            else:
                outcome = None

            # ---- policy (identical observation to DiffPhysDrone training, main_cuda.py)
            fwd = R[:, 0].copy()
            fwd[2] = 0
            fwd /= np.linalg.norm(fwd)
            up = np.array([0.0, 0.0, 1.0])
            Rh = np.stack([fwd, np.cross(up, fwd), up], -1)  # yaw-only body frame
            tv = p_target - p
            tv = tv / max(np.linalg.norm(tv), 1e-6) * min(np.linalg.norm(tv), speed)
            local_v = v @ Rh
            state = np.concatenate([local_v, tv @ Rh, R[:, 2], [a.margin]]).astype(np.float32)
            x = torch.from_numpy(3 / np.clip(depth, 0.3, 24) - 0.6)[None, None]
            x = F.max_pool2d(x, 4, 4)
            with torch.no_grad():
                act, h = model(x, torch.from_numpy(state)[None], h)
            act = act[0].numpy().reshape(3, 2)
            a_pred, v_pred = Rh @ act[:, 0], Rh @ act[:, 1]
            a_set = a_pred - v_pred
            a_set[2] += 9.80665
            thrust = float(np.linalg.norm(a_set))
            up_vec = a_set / thrust
            thrust += local_v[2] * abs(local_v[2]) * 0.01
            fv = R[:, 0] * 5 + (p_target - p)
            fv[2] = (fv[0] * up_vec[0] + fv[1] * up_vec[1]) / -up_vec[2]
            fv /= np.linalg.norm(fv)
            left = np.cross(up_vec, fv)
            roll = math.atan2(left[2], up_vec[2])
            pitch = math.asin(-fv[2])      # AirSim's RPYT API takes pitch and yaw negated w.r.t. NED Euler angles
            yaw = math.atan2(fv[1], fv[0])
            thr = float(np.clip(thrust / 9.80665 * HOVER_THR, 0.0, 1.0))

            if ui is not None:
                chase = self.chase_view(st, snap=(step == 0))
                quit_req = ui.draw(chase, rgb, depth, x[0, 0].numpy(), key, course, t_sim, speeds[-1], dist, outcome,
                                   wall_rate=(t_sim / max(time.time() - wall0, 1e-3)))
                if quit_req:
                    outcome = outcome or "aborted"
                if step == 45 and self.args.save_frames:
                    os.makedirs(OUT, exist_ok=True)
                    cv2.imwrite(os.path.join(OUT, f"frame_{key}_s{course['seed']}_v{speed:g}_d{course['density']:g}.png"),
                                ui.last_img)
            if outcome is not None:
                break
            c.moveByRollPitchYawThrottleAsync(roll, pitch, yaw, thr, 0.5, VEH)
            c.simContinueForTime(CTL_DT)
            while not c.simIsPause():
                time.sleep(0.002)
            step += 1
        c.simPause(False)
        c.moveByVelocityAsync(0, 0, 0, 2, vehicle_name=VEH)
        res = {"policy": key, "outcome": outcome, "collided_with": collided_with, "time_s": round(t_sim, 2),
               "avg_speed": round(float(np.mean(speeds)), 2), "max_speed": round(float(np.max(speeds)), 2),
               "path_len": round(float(sum(np.linalg.norm(np.diff(np.array([r[1:4] for r in traj]), axis=0), axis=1))), 2),
               "final_dist": round(dist, 2), "steps": step, "wall_s": round(time.time() - wall0, 1), "traj": traj}
        print(f"[{key}] {outcome.upper():7s} t={res['time_s']:5.1f}s (wall {res['wall_s']:.0f}s)  avg {res['avg_speed']:.1f} m/s  max {res['max_speed']:.1f} m/s"
              + (f"  hit {collided_with}" if collided_with else ""))
        return res


# -------------------------------------------------------------------------------------------------------------- UI
class UI:
    WIN = "ECE780 policy view"

    W, H = 1280, 740   # canvas size (the window itself is freely resizable; the canvas is scaled to fit)

    def __init__(self, record=False):
        try:  # crisp, correctly-sized window under Windows display scaling
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        cv2.namedWindow(self.WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(self.WIN, np.zeros((self.H, self.W, 3), np.uint8))
        cv2.waitKey(1)
        # Keys typed into the AirSim window go to AirSim (its 1/2/3 toggle sub-windows), so keep this window
        # visible on top, at the top-right of the primary screen.
        try:
            import ctypes
            sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
            scale = min(1.0, 0.5 * sw / self.W, 0.85 * sh / self.H)
            w, h = int(self.W * scale), int(self.H * scale)
            cv2.resizeWindow(self.WIN, w, h)
            cv2.moveWindow(self.WIN, max(sw - w - 20, 0), 30)
        except Exception:
            cv2.resizeWindow(self.WIN, self.W * 3 // 4, self.H * 3 // 4)
        cv2.setWindowProperty(self.WIN, cv2.WND_PROP_TOPMOST, 1)
        self.swap = False   # 't' swaps the big panel between the chase view and the drone's FPV camera
        self.writer = None
        self.recording = False
        self.status = []
        self.pending_key = None
        self.margin = 0.25
        self.last_img = None
        if record:
            self.toggle_record()

    def toggle_record(self):
        if self.recording:
            self.writer.release()
            self.writer = None
            self.recording = False
            print("recording stopped")
        else:
            os.makedirs(OUT, exist_ok=True)
            fn = os.path.join(OUT, datetime.now().strftime("demo_%Y%m%d_%H%M%S.mp4"))
            self.writer = cv2.VideoWriter(fn, cv2.VideoWriter_fourcc(*"mp4v"), 15, (self.W, self.H))
            self.recording = True
            print("recording to", fn)

    def compose(self, chase, rgb, depth, net_in, key, course, t, spd, dist, outcome, wall_rate=None, banner=None):
        canvas = np.full((self.H, self.W, 3), 24, np.uint8)
        put = lambda s, xy, sc=0.6, c=(235, 235, 235), th=1: cv2.putText(canvas, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, c, th, cv2.LINE_AA)

        def panel(img, x, y, w, h, label, interp=cv2.INTER_LINEAR):
            canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=interp)
            (tw, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(canvas, (x, y), (x + tw + 10, y + th_ + 10), (0, 0, 0), -1)
            put(label, (x + 5, y + th_ + 5), 0.45, (230, 230, 230))

        d = np.clip(np.log(np.clip(depth, 0.3, 30) / 0.3) / np.log(100.0), 0, 1)  # log scale, 0.3-30 m
        dvis = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        n = np.clip((net_in + 0.6) / 4.0, 0, 1)
        nvis = cv2.applyColorMap((255 * n).astype(np.uint8), cv2.COLORMAP_MAGMA)
        big, small = (chase, "third-person chase camera"), (rgb, "drone FPV camera")
        if self.swap:
            big, small = small, big
        panel(big[0], 10, 62, 800, 600, big[1] + "   [t] swap")
        panel(small[0], 822, 62, 448, 336, small[1])
        panel(dvis, 822, 410, 220, 165, "depth 64x48 (log)", cv2.INTER_NEAREST)
        panel(nvis, 1050, 410, 220, 165, "net input 16x12", cv2.INTER_NEAREST)

        name, _, col = POLICIES[key]
        put(f"policy {key}: {name}", (10, 28), 0.75, col, 2)
        hud = (f"t {t:4.1f}s   speed {spd:4.1f} m/s   target {course['speed']:.0f} m/s   to goal {dist:5.1f} m   "
               f"density x{course['density']:.2f}   margin {self.margin:.2f} m")
        put(hud, (14, 52), 0.55, (255, 255, 255), 1)
        put("policy sees only the depth image,", (822, 600), 0.45, (170, 170, 170))
        put("velocity, goal direction and attitude", (822, 620), 0.45, (170, 170, 170))
        if wall_rate is not None:
            put(f"sim/wall speed {wall_rate:.2f}x", (822, 650), 0.45, (170, 170, 170))
        if outcome:
            colr = {"goal": (80, 220, 80), "crash": (60, 60, 255), "timeout": (0, 200, 255)}.get(outcome, (200, 200, 200))
            (tw, _), _ = cv2.getTextSize(outcome.upper(), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 5)
            put(outcome.upper(), (410 - tw // 2, 380), 2.2, (0, 0, 0), 9)
            put(outcome.upper(), (410 - tw // 2, 380), 2.2, colr, 5)
        if self.recording:
            cv2.circle(canvas, (self.W - 20, 22), 8, (0, 0, 255), -1)
            put("REC", (self.W - 70, 28), 0.55, (0, 0, 255), 2)
        if banner:
            for i, line in enumerate(banner):
                put(line, (14, self.H - 8 - 19 * (len(banner) - 1 - i)), 0.5, (200, 230, 255))
        return canvas

    def draw(self, *a, **kw):
        img = self.compose(*a, **kw)
        self.last_img = img
        cv2.imshow(self.WIN, img)
        if self.writer is not None:
            self.writer.write(img)
        k = poll_key(1)
        if k in (27, ord("q")):
            return True
        if k == ord("t"):        # view swap works mid-flight
            self.swap = not self.swap
        elif k == ord("v"):
            self.toggle_record()
        elif k != 255:
            self.pending_key = k
        return False


def poll_key(wait_ms):
    """Key from the policy-view window (cv2) or, as a fallback, from the terminal running this script."""
    k = cv2.waitKey(wait_ms) & 0xFF
    if k == 255:
        try:
            import msvcrt
            if msvcrt.kbhit():
                k = ord(msvcrt.getwch()[0]) & 0xFF
        except Exception:
            pass
    return k


HELP = ["Type keys HERE (or in the terminal) - not in the AirSim window, where 1/2/3 toggle its camera insets.",
        "[SPACE] fly   [c] compare A vs B   [1/2/3] policy A0/A1/B   [+/-] speed   [ ] ] density",
        "[t] swap chase/FPV view   [m] margin 0.1-0.3   [n] new course   [v] record   [q] quit   (window is resizable)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="A0", choices=list(POLICIES))
    ap.add_argument("--speed", type=float, default=7.0, help="target speed m/s (training: 3-13)")
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--alt", type=float, default=1.3, help="flight altitude above ground (m)")
    ap.add_argument("--margin", type=float, default=0.25, help="safety-margin input (training: 0.1-0.3 m)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--batch", default=None,
                    help="non-interactive: 'speeds=4,7,10;seeds=1,2,3;policies=A0,B' -> runs all, writes demo/out/batch_*.json")
    ap.add_argument("--save_frames", action="store_true", help="save the policy view at t=3 s of each flight")
    ap.add_argument("--autostart", action="store_true", help="interactive mode: run one A-vs-B comparison on startup")
    ap.add_argument("--show", default=None, help="re-spawn a saved course_*.json / compare_*.json and draw its trails")
    args = ap.parse_args()

    c = airsim.MultirotorClient()
    c.confirmConnection()
    os.makedirs(OUT, exist_ok=True)
    if args.show:
        course = json.load(open(args.show))
        spawn_course(c, course)
        draw_trails(c, course, course.get("runs", []))
        print("shown", args.show)
        return
    flyer = Flyer(c, args)

    if args.batch:
        spec = dict(kv.split("=") for kv in args.batch.split(";"))
        speeds = [float(s) for s in spec.get("speeds", "7").split(",")]
        seeds = [int(s) for s in spec.get("seeds", "1").split(",")]
        pols = spec.get("policies", "A0,B").split(",")
        dens = [float(s) for s in spec.get("density", str(args.density)).split(",")]
        ui = UI(record=args.record)
        ui.margin = args.margin
        results = []
        for d in dens:
            for sp in speeds:
                for sd in seeds:
                    course = make_course(sd, sp, d, args.alt)
                    spawn_course(c, course)
                    runs = []
                    for k in pols:
                        r = flyer.fly(course, k, ui)
                        r.update({"seed": sd, "speed_cmd": sp, "density": d})
                        runs.append(r)
                    results += runs
                    draw_trails(c, course, runs)
                    with open(os.path.join(OUT, f"course_s{sd}_v{sp:g}_d{d:g}.json"), "w") as f:
                        json.dump({**course, "runs": runs}, f)
        fn = os.path.join(OUT, datetime.now().strftime("batch_%Y%m%d_%H%M%S.json"))
        with open(fn, "w") as f:
            json.dump(results, f)
        print("wrote", fn)
        if ui.writer is not None:
            ui.writer.release()
        return

    ui = UI(record=args.record)
    ui.margin = args.margin
    print("\n=== ECE780 AirSim demo ===\nControls: click the 'ECE780 policy view' window (always on top, top-right) or "
          "this terminal, then\n  SPACE fly | c compare A vs B | 1/2/3 policy | +/- speed | [ ] density | m margin | "
          "t swap view | n new course | v record | q quit\n(Keys typed into the AirSim window go to AirSim itself.)\n")
    key, speed, density, seed = args.policy, args.speed, args.density, args.seed
    course = make_course(seed, speed, density, args.alt)
    spawn_course(c, course)
    flyer.setup_vehicle(course["start"], 0.0)
    last = []
    runs_here = []
    if args.autostart:
        ui.pending_key = ord("c")  # fly A0 then B once on startup
    while True:
        depth, rgb, st = flyer.observe()
        k = st.kinematics_estimated
        p = ned2flu(k.position)
        dist = float(np.linalg.norm(ned2flu(Vector3r(*course["goal"])) - p))
        x = F.max_pool2d(torch.from_numpy(3 / np.clip(depth, 0.3, 24) - 0.6)[None, None], 4, 4)
        banner = list(last) + HELP
        chase = flyer.chase_view(st)
        img = ui.compose(chase, rgb, depth, x[0, 0].numpy(), key, {**course, "speed": speed, "density": density}, 0.0,
                         float(np.linalg.norm(ned2flu(k.linear_velocity))), dist, None, banner=banner)
        ui.last_img = img
        cv2.imshow(ui.WIN, img)
        kk = poll_key(30)
        if kk == ord("t"):
            ui.swap = not ui.swap
            continue
        if ui.pending_key is not None:
            kk, ui.pending_key = ui.pending_key, None
        if kk in (27, ord("q")):
            break
        if kk in (ord("1"), ord("2"), ord("3")):
            key = ["A0", "A1", "B"][kk - ord("1")]
        elif kk in (ord("+"), ord("=")):
            speed = min(speed + 1, 14)
        elif kk == ord("-"):
            speed = max(speed - 1, 2)
        elif kk == ord("]"):
            density = round(density * 1.25, 2)
        elif kk == ord("["):
            density = round(density * 0.8, 2)
        elif kk == ord("v"):
            ui.toggle_record()
        elif kk == ord("m"):  # cycle the policy's safety-margin input over the training range
            args.margin = {0.1: 0.2, 0.2: 0.25, 0.25: 0.3, 0.3: 0.1}.get(round(args.margin, 2), 0.25)
            ui.margin = args.margin
        elif kk == ord("n"):
            seed += 1
        if kk in (ord("+"), ord("="), ord("-"), ord("]"), ord("["), ord("n")):
            course = make_course(seed, speed, density, args.alt)
            spawn_course(c, course)
            flyer.setup_vehicle(course["start"], 0.0)
            runs_here = []
        elif kk == ord(" "):
            r = flyer.fly(course, key, ui)
            runs_here = [x for x in runs_here if x["policy"] != key] + [r]
            draw_trails(c, course, runs_here)
            last = [f"last: {key} {r['outcome'].upper()} in {r['time_s']:.1f}s, avg {r['avg_speed']:.1f} m/s"]
            json.dump({**course, "runs": [r]}, open(os.path.join(OUT, f"run_{datetime.now():%H%M%S}_{key}.json"), "w"))
        elif kk == ord("c"):
            runs_here = [flyer.fly(course, kk2, ui) for kk2 in ("A0", "B")]
            draw_trails(c, course, runs_here)
            last = [" | ".join(f"{r['policy']}: {r['outcome'].upper()} {r['time_s']:.1f}s avg {r['avg_speed']:.1f} m/s"
                               for r in runs_here)]
            json.dump({**course, "runs": runs_here}, open(os.path.join(OUT, f"compare_{datetime.now():%H%M%S}.json"), "w"))
    if ui.writer is not None:
        ui.writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
