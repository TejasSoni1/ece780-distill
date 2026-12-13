"""Closed-loop 10 Hz lock-stepped AirSim runner, batch evaluator, and presentation MP4 recorder
for NTNU's full RL Teacher vs Eduardo's distilled students.

Modes:
  - eval     : paired batch evaluation across obstacle densities (0/10/20/30) and policies (teacher, dagger_r4, bc)
  - compare  : fly Teacher vs Student(s) on one corridor and render individual + side-by-side 1080p MP4s
  - showcase : fly Teacher vs DAgger-r4 on the curated Fig.6-style cluttered corridor and render 1080p presentation clips
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import airsim
import cv2
import numpy as np
from airsim.types import DrivetrainType, PIDGains, Pose, Quaternionr, Vector3r, VelocityControllerGains, YawMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from airsim_ntnu.arena import (
    make_corridor_episode,
    make_dynamic_corridor,
    make_l_turn_corridor,
    make_long_corridor,
    make_outdoor_corridor,
    make_showcase_corridor,
    spawn_arena,
    update_moving_obstacles,
)
from airsim_ntnu.frames import (
    CAM_MOUNT_FLU,
    CAM_MOUNT_FRD,
    CTL_DT,
    CameraServo,
    airsim_quat_to_R_flu,
    arena_flu_to_ned_pos,
    euler_xyz_to_rotmat,
    flu_cam_angles_to_airsim_pry,
    flu_vel_cmd_to_ned,
    ned_pos_to_arena_flu,
    ned_to_flu_vec,
    rotmat_to_euler_xyz,
)
from airsim_ntnu.occupancy_map import OccupancyMapper
from airsim_ntnu.policies import NTNUTeacherAgent, make_agent
from airsim_ntnu.renderer import POLICY_META, compose_hud_frame, compose_side_by_side_frame, draw_ar_chase_overlay
from eval.harness import wilson

VEH = "drone"
CAM = "active_cam"
CHASE_CAM = "chase"
CHASE_HFOV_DEG = 80.0
GOAL_RADIUS_M = 1.0
MAX_STEPS = 150  # 15.0 s at 10 Hz


class AirSimNTNURunner:
    def __init__(
        self,
        client: airsim.MultirotorClient,
        policy_keys: List[str],
        device: str = "cpu",
        deterministic_teacher: bool = True,
        sample_dce: bool = False,
        cam_mount_frd: Optional[Tuple[float, float, float]] = None,
        drone_scale: float = 0.5,
        vel_kp: float = 0.5,
        speed_scale: float = 1.0,
        depth_noise: str = "none",
    ):
        self.c = client
        self.cam_mount_frd = np.asarray(cam_mount_frd if cam_mount_frd is not None else CAM_MOUNT_FRD, dtype=np.float64)
        self.cam_mount_flu = ned_to_flu_vec(self.cam_mount_frd)
        self.drone_scale = float(drone_scale)
        self.vel_kp = float(vel_kp)
        self.speed_scale = float(speed_scale)
        self.depth_noise = str(depth_noise)
        self.agents = {}
        for k in policy_keys:
            if k == "teacher":
                self.agents[k] = make_agent(k, device=device, deterministic=deterministic_teacher, sample_dce=sample_dce)
            else:
                self.agents[k] = make_agent(k, device=device)
        self.obs_mapper = OccupancyMapper(pixel_stride=2, n_free_steps=51)
        self.chase_yaw: Optional[float] = None

    def _set_active_cam(self, pitch_flu: float, yaw_flu: float):
        p, r, y = flu_cam_angles_to_airsim_pry(pitch_flu, yaw_flu)
        pose = Pose(Vector3r(*self.cam_mount_frd), airsim.to_quaternion(p, r, y))
        self.c.simSetCameraPose(CAM, pose, vehicle_name=VEH)

    def _setup_vehicle(self, ep: Dict):
        c = self.c
        origin = np.asarray(ep["origin_ned"], dtype=np.float64)
        start_ned = arena_flu_to_ned_pos(ep["start_flu"], origin)
        yaw_ned = -float(ep["start_yaw_flu"])
        q_start = airsim.to_quaternion(0.0, 0.0, yaw_ned)
        pose = Pose(Vector3r(float(start_ned[0]), float(start_ned[1]), float(start_ned[2])), q_start)

        c.simPause(False)
        c.reset()
        time.sleep(0.25)
        c.enableApiControl(True, VEH)
        c.armDisarm(True, VEH)
        if abs(self.drone_scale - 1.0) > 1e-3:
            c.simSetObjectScale(VEH, Vector3r(self.drone_scale, self.drone_scale, self.drone_scale))
        if self.vel_kp > 0:
            c.setVelocityControllerGains(
                VelocityControllerGains(
                    x_gains=PIDGains(self.vel_kp, 0.0, 0.0),
                    y_gains=PIDGains(self.vel_kp, 0.0, 0.0),
                    z_gains=PIDGains(2.0, 0.0, 0.0),
                ),
                VEH,
            )
        for _ in range(3):
            c.simSetVehiclePose(pose, ignore_collision=True, vehicle_name=VEH)
            time.sleep(0.04)
        c.moveByVelocityAsync(0, 0, 0, 0.45, vehicle_name=VEH).join()
        c.simSetVehiclePose(pose, ignore_collision=True, vehicle_name=VEH)
        self._set_active_cam(0.0, 0.0)
        c.simGetCollisionInfo(VEH)
        c.simPause(True)
        # Advance 1 tiny tick so camera pose & depth buffer reflect the fresh start pose
        c.simContinueForTime(0.02)
        while not c.simIsPause():
            time.sleep(0.002)
        # Measure actual world camera offset in body FLU (accounts for actor scale automatically)
        k_st = c.getMultirotorState(VEH).kinematics_estimated
        ci = c.simGetCameraInfo(CAM, VEH).pose.position
        d_ned = np.array([ci.x_val - k_st.position.x_val, ci.y_val - k_st.position.y_val, ci.z_val - k_st.position.z_val])
        R_flu = airsim_quat_to_R_flu(k_st.orientation.w_val, k_st.orientation.x_val, k_st.orientation.y_val, k_st.orientation.z_val)
        self.cam_mount_flu = R_flu.T @ ned_to_flu_vec(d_ned)
        if "teacher" in self.agents:
            self.agents["teacher"].cam_mount_flu = self.cam_mount_flu

    def _capture_onboard(self, need_rgb: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        reqs = [airsim.ImageRequest(CAM, airsim.ImageType.DepthPlanar, True, False)]
        if need_rgb:
            reqs.append(airsim.ImageRequest(CAM, airsim.ImageType.Scene, False, False))
        resp = self.c.simGetImages(reqs, VEH)
        depth = np.asarray(airsim.get_pfm_array(resp[0]), dtype=np.float32).reshape(resp[0].height, resp[0].width)
        rgb = None
        if need_rgb:
            raw = np.frombuffer(resp[1].image_data_uint8, dtype=np.uint8)
            rgb = raw.reshape(resp[1].height, resp[1].width, 3) if raw.size else np.zeros((270, 480, 3), np.uint8)
        return depth, rgb

    def _capture_chase(self, ep: Dict, pos_flu: np.ndarray, yaw_flu: float, snap: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Place interior chase camera cleanly inside the corridor behind & above the drone and capture RGB.
        Returns (chase_bgr, cam_pos_flu, cam_R_flu) for AR 3D overlay projection.
        """
        origin = np.asarray(ep["origin_ned"], dtype=np.float64)
        lo = np.asarray(ep["bounds_min"], dtype=np.float64)
        hi = np.asarray(ep["bounds_max"], dtype=np.float64)
        goal_flu = np.asarray(ep["goal_flu"], dtype=np.float64)

        # Look smoothly along the corridor toward the goal + drone heading so the view stays cinematic inside the room
        dir_goal = goal_flu - pos_flu
        target_yaw = math.atan2(dir_goal[1], dir_goal[0]) if math.hypot(dir_goal[0], dir_goal[1]) > 0.8 else yaw_flu
        if snap or self.chase_yaw is None:
            self.chase_yaw = target_yaw
        else:
            diff = math.atan2(math.sin(target_yaw - self.chase_yaw), math.cos(target_yaw - self.chase_yaw))
            self.chase_yaw += 0.14 * diff

        # Position 2.5 m behind and 0.95 m above the drone, clamped strictly inside the walls/ceiling
        back, up = 2.55, 0.95
        cam_flu = np.array([
            pos_flu[0] - back * math.cos(self.chase_yaw),
            pos_flu[1] - back * math.sin(self.chase_yaw),
            pos_flu[2] + up,
        ], dtype=np.float64)
        cam_flu = np.clip(cam_flu, lo + 0.35, hi - 0.35)

        # Aim camera directly at a point slightly ahead of the drone
        aim_pt = pos_flu + np.array([0.8 * math.cos(self.chase_yaw), 0.8 * math.sin(self.chase_yaw), -0.10])
        delta = aim_pt - cam_flu
        horiz = max(1e-4, math.hypot(delta[0], delta[1]))
        cam_yaw_flu = math.atan2(delta[1], delta[0])
        cam_pitch_flu = math.atan2(-delta[2], horiz)  # +pitch_flu = look down
        cam_R_flu = euler_xyz_to_rotmat(0.0, cam_pitch_flu, cam_yaw_flu)

        cam_ned = arena_flu_to_ned_pos(cam_flu, origin)
        p_as, r_as, y_as = flu_cam_angles_to_airsim_pry(cam_pitch_flu, cam_yaw_flu)
        self.c.simSetCameraPose(
            CHASE_CAM,
            Pose(Vector3r(float(cam_ned[0]), float(cam_ned[1]), float(cam_ned[2])), airsim.to_quaternion(p_as, r_as, y_as)),
            external=True,
        )
        r = self.c.simGetImages([airsim.ImageRequest(CHASE_CAM, airsim.ImageType.Scene, False, False)], external=True)[0]
        raw = np.frombuffer(r.image_data_uint8, dtype=np.uint8)
        img = raw.reshape(r.height, r.width, 3) if raw.size else np.zeros((540, 960, 3), np.uint8)
        return img, cam_flu, cam_R_flu

    def fly_episode(
        self,
        ep: Dict,
        policy_key: str,
        render: bool = False,
        show_window: bool = False,
        record_path: Optional[str] = None,
        return_frames: bool = False,
        max_steps: Optional[int] = None,
    ) -> Tuple[Dict, List[np.ndarray]]:
        c = self.c
        agent = self.agents[policy_key]
        lo = tuple(ep["bounds_min"])
        hi = tuple(ep["bounds_max"])
        if max_steps is None:
            max_steps = int(ep.get("max_steps", MAX_STEPS))
        # Ensure global occupancy map covers the full arena at 0.1 m resolution
        map_lo = (min(-6.0, lo[0]), min(-4.0, lo[1]), min(-3.0, lo[2]))
        map_hi = (max(6.0, hi[0]), max(4.0, hi[1]), max(3.0, hi[2]))
        self.obs_mapper.configure_bounds(map_lo, map_hi)
        if isinstance(agent, NTNUTeacherAgent):
            agent.mapper.configure_bounds(map_lo, map_hi)
        agent.reset()
        servo = CameraServo(tau=0.25, dt=CTL_DT)
        servo.reset(0.0, 0.0)
        self.chase_yaw = None

        origin = np.asarray(ep["origin_ned"], dtype=np.float64)
        goal_flu = np.asarray(ep["goal_flu"], dtype=np.float64)
        pcol = POLICY_META.get(policy_key, {"color": (200, 200, 200)})["color"]

        self._setup_vehicle(ep)
        update_moving_obstacles(c, ep, ep.get("_moving_actors", []), 0.0)
        t0_ns = c.getMultirotorState(VEH).timestamp
        prev_action_phys = np.zeros(6, dtype=np.float64)
        noise_rng = np.random.default_rng(int(ep["seed"]) + 77777)

        traj_flu: List[np.ndarray] = []
        vels_flu: List[np.ndarray] = []
        actions_hist: List[np.ndarray] = []
        speeds: List[float] = []
        history_cam: List[Tuple[float, float, float]] = []
        infer_ms: List[float] = []
        frames: List[np.ndarray] = []
        writer = None
        if record_path:
            os.makedirs(os.path.dirname(os.path.abspath(record_path)), exist_ok=True)
            writer = cv2.VideoWriter(record_path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))

        outcome = "timeout"
        collided_with = ""
        wall0 = time.time()
        need_visuals = render or show_window or (record_path is not None) or return_frames

        for step in range(max_steps + 1):
            t_sim = step * CTL_DT
            update_moving_obstacles(c, ep, ep.get("_moving_actors", []), t_sim)
            depth_m, fpv_rgb = self._capture_onboard(need_rgb=need_visuals)
            if self.depth_noise != "none":
                # Realistic RealSense D455 depth noise: quadratic stereo noise + stereo dropout + close-range multipath outliers
                d_clean = np.clip(np.where(np.isfinite(depth_m), depth_m, 10.0), 0.2, 10.0)
                sigma = 0.010 * (d_clean ** 2)
                d_noisy = d_clean + noise_rng.normal(0.0, sigma).astype(np.float32)
                u = noise_rng.random(d_noisy.shape)
                if self.depth_noise == "d455":
                    # 3% stereo holes (<0.2m -> -1) + 1.5% close specular/multipath outliers (0.4-2.5m)
                    d_noisy = np.where(u < 0.03, 0.05, d_noisy)
                    outliers = (u >= 0.03) & (u < 0.045)
                    d_noisy = np.where(outliers, noise_rng.uniform(0.4, 2.5, size=d_noisy.shape).astype(np.float32), d_noisy)
                elif self.depth_noise == "heavy":
                    d_noisy = np.where(u < 0.06, 0.05, d_noisy)
                    outliers = (u >= 0.06) & (u < 0.10)
                    d_noisy = np.where(outliers, noise_rng.uniform(0.35, 2.2, size=d_noisy.shape).astype(np.float32), d_noisy)
                depth_m = np.clip(d_noisy, 0.05, 10.0).astype(np.float32)
            st = c.getMultirotorState(VEH)
            k = st.kinematics_estimated

            pos_flu = ned_pos_to_arena_flu([k.position.x_val, k.position.y_val, k.position.z_val], origin)
            R_body_flu = airsim_quat_to_R_flu(k.orientation.w_val, k.orientation.x_val, k.orientation.y_val, k.orientation.z_val)
            vel_world_flu = ned_to_flu_vec([k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val])
            ang_body_flu = ned_to_flu_vec([k.angular_velocity.x_val, k.angular_velocity.y_val, k.angular_velocity.z_val])
            _, _, drone_yaw_flu = rotmat_to_euler_xyz(R_body_flu)

            speed = float(np.linalg.norm(vel_world_flu))
            dist_goal = float(np.linalg.norm(goal_flu - pos_flu))
            traj_flu.append(pos_flu.copy())
            vels_flu.append(vel_world_flu.copy())
            speeds.append(speed)
            history_cam.append((servo.pitch, servo.yaw, dist_goal))

            # Check termination before stepping action
            col = c.simGetCollisionInfo(VEH)
            step_outcome = None
            if col.has_collided and col.time_stamp > t0_ns + 1.5e8:
                step_outcome = "crash"
                collided_with = col.object_name
            elif dist_goal < GOAL_RADIUS_M:
                step_outcome = "success"
            elif step >= max_steps:
                step_outcome = "timeout"

            # Step policy
            R_cam_local = servo.R_local_flu()
            a_raw, a_phys, extras = agent.step(
                depth_m=depth_m,
                pos_flu=pos_flu,
                R_body_flu=R_body_flu,
                vel_world_flu=vel_world_flu,
                ang_vel_body_flu=ang_body_flu,
                goal_flu=goal_flu,
                cam_pitch=servo.pitch,
                cam_yaw=servo.yaw,
                R_cam_local_flu=R_cam_local,
                prev_action_phys=prev_action_phys,
            )
            infer_ms.append(float(extras.get("timing_ms", {}).get("total", 0.0)))
            actions_hist.append(a_phys.copy())

            # Maintain universal occupancy mapper for consistent Exploration % across Teacher & Students
            if isinstance(agent, NTNUTeacherAgent):
                active_mapper = agent.mapper
            else:
                cam_pos_flu = pos_flu + R_body_flu @ self.cam_mount_flu
                self.obs_mapper.update(depth_m, cam_pos_flu, R_body_flu @ R_cam_local)
                active_mapper = self.obs_mapper
            explo_bounds, explo_box = active_mapper.exploration_fraction(lo, hi)

            if need_visuals:
                chase_rgb, c_pos, c_R = self._capture_chase(ep, pos_flu, drone_yaw_flu, snap=(step == 0))
                chase_ar = draw_ar_chase_overlay(
                    chase_rgb, c_pos, c_R, CHASE_HFOV_DEG, goal_flu, traj_flu,
                    pos_flu, R_body_flu, R_cam_local, pcol, t_sim,
                )
                hud = compose_hud_frame(
                    policy_key=policy_key, ep=ep, chase_ar=chase_ar, fpv_rgb=fpv_rgb, depth_m=depth_m,
                    extras=extras, mapper=active_mapper, traj_flu=traj_flu, drone_pos_flu=pos_flu,
                    drone_yaw_flu=drone_yaw_flu, cam_pitch=servo.pitch, cam_yaw=servo.yaw,
                    speed=speed, dist_goal=dist_goal, explo_pct=explo_bounds * 100.0,
                    t_sim=t_sim, a_phys=a_phys, history_cam=history_cam, outcome=step_outcome,
                )
                if writer is not None:
                    # Hold final outcome frame for 1.5 s (15 frames) so viewers see the result cleanly
                    n_rep = 15 if step_outcome is not None else 1
                    for _ in range(n_rep):
                        writer.write(hud)
                if return_frames:
                    frames.append(hud)
                if show_window:
                    cv2.imshow("ECE780 AirSim NTNU Demo", cv2.resize(hud, (1280, 720)))
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        step_outcome = step_outcome or "aborted"

            if step_outcome is not None:
                outcome = step_outcome
                break

            # Advance camera servo & apply new camera pose + velocity command
            if abs(self.speed_scale - 1.0) > 1e-3:
                a_phys = a_phys.copy()
                a_phys[0:3] *= self.speed_scale
                a_phys[3] *= min(1.5, self.speed_scale)
            servo.step(float(a_phys[4]), float(a_phys[5]))
            self._set_active_cam(servo.pitch, servo.yaw)
            v_ned, yr_deg = flu_vel_cmd_to_ned(a_phys[0:3], float(a_phys[3]), drone_yaw_flu)
            c.moveByVelocityAsync(
                float(v_ned[0]), float(v_ned[1]), float(v_ned[2]), 0.20,
                drivetrain=DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=YawMode(is_rate=True, yaw_or_rate=float(yr_deg)),
                vehicle_name=VEH,
            )
            prev_action_phys = a_phys.copy()
            c.simContinueForTime(CTL_DT)
            while not c.simIsPause():
                time.sleep(0.002)

        if writer is not None:
            writer.release()
        c.simPause(False)
        c.moveByVelocityAsync(0, 0, 0, 0.4, vehicle_name=VEH)

        pts = np.asarray(traj_flu, dtype=np.float64)
        vels = np.asarray(vels_flu, dtype=np.float64)
        acts = np.asarray(actions_hist, dtype=np.float64)
        path_len = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
        straight_dist = float(np.linalg.norm(goal_flu - np.asarray(ep["start_flu"])))
        path_eff = float(straight_dist / max(path_len, 1e-6)) if outcome == "success" else 0.0

        # Smoothness & oscillation metrics
        if len(acts) >= 2:
            da = np.diff(acts, axis=0)
            nav_tv = float(np.linalg.norm(da[:, 0:4], axis=1).mean())
            cam_tv = float(np.linalg.norm(da[:, 4:6], axis=1).mean())
            yaw_tv = float(np.abs(da[:, 3]).mean())
            dur_s = max(CTL_DT, (len(acts) - 1) * CTL_DT)
            # Count direction reversals exceeding small deadband (0.08 m/s or rad/s)
            def flip_hz(sig, deadband=0.08):
                nz = sig[np.abs(sig) > deadband]
                if len(nz) < 2:
                    return 0.0
                return float((np.sign(nz[1:]) != np.sign(nz[:-1])).sum()) / dur_s
            vy_flip_hz = flip_hz(acts[:, 1], 0.08)
            yaw_flip_hz = flip_hz(acts[:, 3], 0.08)
        else:
            nav_tv = cam_tv = yaw_tv = vy_flip_hz = yaw_flip_hz = 0.0
        accel_rms = float(np.sqrt(np.mean(np.sum((np.diff(vels, axis=0) / CTL_DT) ** 2, axis=1)))) if len(vels) >= 2 else 0.0

        explo_bounds, explo_box = (agent.mapper if isinstance(agent, NTNUTeacherAgent) else self.obs_mapper).exploration_fraction(lo, hi)
        cam_pitches = [abs(math.degrees(x[0])) for x in history_cam]
        cam_yaws = [abs(math.degrees(x[1])) for x in history_cam]

        res = {
            "policy": policy_key,
            "preset": ep["preset"],
            "seed": ep["seed"],
            "n_obstacles": ep["n_obstacles"],
            "outcome": outcome,
            "collided_with": collided_with,
            "steps": len(traj_flu) - 1,
            "time_s": round((len(traj_flu) - 1) * CTL_DT, 2),
            "path_len_m": round(path_len, 2),
            "straight_dist_m": round(straight_dist, 2),
            "path_efficiency": round(path_eff, 3),
            "final_dist_m": round(dist_goal, 2),
            "avg_speed_ms": round(float(np.mean(speeds)), 3),
            "exploration_bounds": round(float(explo_bounds), 4),
            "exploration_box": round(float(explo_box), 4),
            "mean_abs_cam_pitch_deg": round(float(np.mean(cam_pitches)), 1),
            "mean_abs_cam_yaw_deg": round(float(np.mean(cam_yaws)), 1),
            "nav_action_tv": round(nav_tv, 4),
            "cam_action_tv": round(cam_tv, 4),
            "yaw_rate_tv": round(yaw_tv, 4),
            "vy_flip_hz": round(vy_flip_hz, 3),
            "yaw_flip_hz": round(yaw_flip_hz, 3),
            "accel_rms": round(accel_rms, 3),
            "median_step_ms": round(float(np.median(infer_ms)), 3),
            "wall_s": round(time.time() - wall0, 1),
            "traj_flu": [[round(float(v), 3) for v in p] for p in traj_flu],
            "actions_phys": [[round(float(v), 3) for v in a] for a in acts],
        }
        print(
            f"  [{policy_key:15s} | {ep['preset']:6s} obs={ep['n_obstacles']:2d} | s={ep['seed']:5d}] "
            f"{outcome.upper():7s} t={res['time_s']:4.1f}s dist={res['final_dist_m']:4.2f}m "
            f"navTV={res['nav_action_tv']:.3f} yawFlip={res['yaw_flip_hz']:.2f}Hz "
            f"explo={res['exploration_bounds']*100:4.1f}% (wall {res['wall_s']:.1f}s)"
            + (f" hit={collided_with}" if collided_with else ""),
            flush=True,
        )
        return res, frames


def write_side_by_side_mp4(
    left_frames: List[np.ndarray],
    right_frames: List[np.ndarray],
    out_path: str,
    fps: int = 10,
    banner: Optional[str] = None,
):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n = max(len(left_frames), len(right_frames))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080))
    kw = {"banner": banner} if banner else {}
    for i in range(n):
        lf = left_frames[min(i, len(left_frames) - 1)]
        rf = right_frames[min(i, len(right_frames) - 1)]
        writer.write(compose_side_by_side_frame(lf, rf, **kw))
    # Hold last frame for 2.0 s
    final = compose_side_by_side_frame(left_frames[-1], right_frames[-1], **kw)
    for _ in range(fps * 2):
        writer.write(final)
    writer.release()
    print(f"Wrote side-by-side comparison video: {out_path} ({n + fps * 2} frames)")


def summarize_results(results: List[Dict]) -> str:
    lines = [
        "| Policy | Preset | Obs | N | Success (95% CI) | Crash | Tmo | Time (s) | Nav Jitter | Yaw Flip/s | Explo % |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    groups = []
    for r in results:
        g = (r["preset"], r["n_obstacles"])
        if g not in groups:
            groups.append(g)
    pol_vals = []
    for r in results:
        if r["policy"] not in pol_vals:
            pol_vals.append(r["policy"])
    for preset, obs in groups:
        for pol in pol_vals:
            sub = [r for r in results if r["preset"] == preset and r["n_obstacles"] == obs and r["policy"] == pol]
            if not sub:
                continue
            n = len(sub)
            n_suc = sum(r["outcome"] == "success" for r in sub)
            n_cra = sum(r["outcome"] == "crash" for r in sub)
            n_tmo = sum(r["outcome"] == "timeout" for r in sub)
            p, lo, hi = wilson(n_suc, n)
            suc_times = [r["time_s"] for r in sub if r["outcome"] == "success"]
            t_str = f"{np.mean(suc_times):.2f}" if suc_times else "-"
            nav_tv = float(np.mean([r.get("nav_action_tv", 0.0) for r in sub]))
            y_flip = float(np.mean([r.get("yaw_flip_hz", 0.0) for r in sub]))
            explo = float(np.mean([r["exploration_bounds"] for r in sub])) * 100.0
            lines.append(
                f"| `{pol}` | {preset} | {obs} | {n} | **{p*100:.1f}%** ({lo*100:.1f}-{hi*100:.1f}%) | "
                f"{n_cra/n*100:.1f}% | {n_tmo/n*100:.1f}% | {t_str} | {nav_tv:.3f} | {y_flip:.2f} | {explo:.1f}% |"
            )
    return "\n".join(lines)


def build_episode(preset: str, seed: int, n_obs: int, ceiling: bool, panels: int, fixed_box: bool) -> Dict:
    if preset == "showcase":
        return make_showcase_corridor(seed=seed)
    if preset == "long_corridor":
        return make_long_corridor(seed=seed, n_obstacles=n_obs, panels=panels)
    if preset == "l_turn":
        return make_l_turn_corridor(seed=seed, n_obstacles=n_obs)
    if preset == "dynamic":
        return make_dynamic_corridor(seed=seed, n_static=n_obs, n_moving=max(8, panels if panels > 0 else 10))
    if preset == "outdoor":
        return make_outdoor_corridor(seed=seed, n_obstacles=n_obs)
    return make_corridor_episode(
        seed=seed, n_obstacles=n_obs, ceiling=ceiling, panels=panels, randomize_bounds=not fixed_box,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["eval", "compare", "showcase"], default="eval")
    ap.add_argument("--preset", choices=["corridor", "long_corridor", "l_turn", "dynamic", "outdoor", "showcase"], default="corridor")
    ap.add_argument("--policies", default="teacher,dagger_r4,bc")
    ap.add_argument("--obstacles", default="0,10,20,30", help="Comma-separated obstacle counts for eval mode")
    ap.add_argument("--episodes", type=int, default=10, help="Episodes per obstacle count")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--fixed_box", action="store_true", help="Use fixed 12x8x6 box instead of randomized [10,12]x[5,8]x[4,6]")
    ap.add_argument("--no_ceiling", action="store_true")
    ap.add_argument("--panels", type=int, default=0)
    ap.add_argument("--cam_mount", default="0.60,0.0,0.0", help="FRD camera mount x,y,z (m, in actor local coords)")
    ap.add_argument("--drone_scale", type=float, default=0.5, help="Quadrotor visual/collision scale (0.5 ~= 0.5m NTNU quad)")
    ap.add_argument("--vel_kp", type=float, default=0.5, help="SimpleFlight horizontal velocity PID Kp (0.5 ~= tau 0.32s Lee)")
    ap.add_argument("--speed_scale", type=float, default=1.0, help="Velocity command multiplier (e.g. 2.0 for 2 m/s agile stress test)")
    ap.add_argument("--depth_noise", choices=["none", "d455", "heavy"], default="none", help="Inject realistic RealSense depth noise/outliers")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--tag", default="", help="Optional filename prefix tag")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "airsim_ntnu"))
    args = ap.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    mount = tuple(float(x) for x in args.cam_mount.split(","))

    c = airsim.MultirotorClient()
    c.confirmConnection()
    runner = AirSimNTNURunner(
        c, policies, device="cpu", cam_mount_frd=mount, drone_scale=args.drone_scale,
        vel_kp=args.vel_kp, speed_scale=args.speed_scale, depth_noise=args.depth_noise,
    )
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode in ("showcase", "compare"):
        preset = "showcase" if args.mode == "showcase" else args.preset
        n_obs = int(args.obstacles.split(",")[0])
        ep = build_episode(preset, args.seed, n_obs, not args.no_ceiling, args.panels, args.fixed_box)
        tag = args.tag or f"{preset}_obs{ep['n_obstacles']}_s{args.seed}"
        spawn_arena(c, ep, textured=True)
        all_frames = {}
        all_res = []
        for pk in policies:
            mp4 = os.path.join(args.out_dir, f"{tag}_{pk}.mp4") if args.record else None
            res, frms = runner.fly_episode(
                ep, pk, render=True, show_window=args.show, record_path=mp4, return_frames=True,
            )
            all_frames[pk] = frms
            all_res.append(res)
            if frms:
                mid = frms[len(frms) // 2]
                cv2.imwrite(os.path.join(args.out_dir, f"{tag}_{pk}_keyframe.png"), mid)
        if len(policies) >= 2 and args.record:
            lp, rp = policies[0], policies[1]
            if lp in all_frames and rp in all_frames:
                lm, rm = POLICY_META[lp], POLICY_META[rp]
                banner = f"ECE 780  |  {lm['title']} ({lm['params']})  vs.  {rm['title']} ({rm['params']})"
                sbs_path = os.path.join(args.out_dir, f"{tag}_{lp}_vs_{rp}_sbs.mp4")
                write_side_by_side_mp4(all_frames[lp], all_frames[rp], sbs_path, banner=banner)
                mid_l = all_frames[lp][len(all_frames[lp]) // 2]
                mid_r = all_frames[rp][len(all_frames[rp]) // 2]
                cv2.imwrite(
                    os.path.join(args.out_dir, f"{tag}_{lp}_vs_{rp}_sbs_keyframe.png"),
                    compose_side_by_side_frame(mid_l, mid_r, banner=banner),
                )
        with open(os.path.join(args.out_dir, f"{tag}_results.json"), "w") as f:
            json.dump({"episode": ep, "runs": all_res}, f, indent=2)
        if args.show:
            cv2.destroyAllWindows()
        return

    # Batch eval mode
    obs_list = [int(x) for x in args.obstacles.split(",") if x.strip()]
    results = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{args.tag}_" if args.tag else f"eval_{args.preset}_"
    for n_obs in obs_list:
        print(f"\n=== Evaluating {args.preset} ({n_obs} obs, panels={args.panels}) x {args.episodes} episodes ({', '.join(policies)}) ===", flush=True)
        for i in range(args.episodes):
            ep_seed = args.seed + n_obs * 1000 + i
            ep = build_episode(args.preset, ep_seed, n_obs, not args.no_ceiling, args.panels, args.fixed_box)
            spawn_arena(c, ep, textured=True)
            for pk in policies:
                mp4 = None
                if args.record and i == 0:
                    mp4 = os.path.join(args.out_dir, f"{prefix}obs{n_obs}_s{ep_seed}_{pk}.mp4")
                res, _ = runner.fly_episode(ep, pk, render=(mp4 is not None), show_window=args.show, record_path=mp4)
                results.append(res)
        with open(os.path.join(args.out_dir, f"{prefix}{ts}.json"), "w") as f:
            json.dump(results, f, indent=2)

    table = summarize_results(results)
    print("\n" + table + "\n", flush=True)
    with open(os.path.join(args.out_dir, f"{prefix}{ts}_summary.md"), "w") as f:
        f.write(table + "\n")
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
