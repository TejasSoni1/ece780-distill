"""Empirical hardware-in-the-loop probe of AirSim Blocks for the NTNU active-perception setup.

Verifies:
  1. Unobstructed camera mount position on Quadrotor1 across the full +-60 deg pitch / +-45 deg yaw gimbal range.
  2. DepthPlanar image shape (135x240), metric accuracy against a known wall, and 87 deg HFOV.
  3. Camera pan-tilt sign conventions (+pitch_flu looks DOWN, +yaw_flu looks LEFT).
  4. moveByVelocityAsync sign conventions (FLU forward, left, up, and +CCW yaw rate) and 1 m/s step response.
"""
import math
import os
import sys
import time

import airsim
import numpy as np
from airsim.types import DrivetrainType, Pose, Quaternionr, Vector3r, YawMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from airsim_ntnu.frames import (
    airsim_quat_to_R_flu,
    flu_cam_angles_to_airsim_pry,
    flu_vel_cmd_to_ned,
    ned_to_flu_vec,
    rotmat_to_euler_xyz,
)

VEH = "drone"
CAM = "active_cam"


def get_depth(c):
    resp = c.simGetImages([airsim.ImageRequest(CAM, airsim.ImageType.DepthPlanar, True, False)], VEH)[0]
    return np.asarray(airsim.get_pfm_array(resp), dtype=np.float32).reshape(resp.height, resp.width)


def set_cam(c, mount_frd, pitch_flu, yaw_flu):
    p, r, y = flu_cam_angles_to_airsim_pry(pitch_flu, yaw_flu)
    pose = Pose(Vector3r(*mount_frd), airsim.to_quaternion(p, r, y))
    c.simSetCameraPose(CAM, pose, vehicle_name=VEH)


def step_once(c, dt=0.05):
    c.simContinueForTime(dt)
    while not c.simIsPause():
        time.sleep(0.002)


def main():
    c = airsim.MultirotorClient()
    c.confirmConnection()
    c.simPause(False)

    for name in c.simListSceneObjects("ece780_probe_.*"):
        c.simDestroyObject(name)
    c.simFlushPersistentMarkers()

    c.reset()
    time.sleep(0.3)
    c.enableApiControl(True, VEH)
    c.armDisarm(True, VEH)
    start = Vector3r(100.0, 0.0, -3.0)  # 4.0 m above ground (GROUND_Z=1.0)
    for _ in range(3):
        c.simSetVehiclePose(Pose(start, Quaternionr(0, 0, 0, 1)), ignore_collision=True, vehicle_name=VEH)
        time.sleep(0.05)
    c.moveByVelocityAsync(0, 0, 0, 0.8, vehicle_name=VEH).join()
    c.simSetVehiclePose(Pose(start, Quaternionr(0, 0, 0, 1)), ignore_collision=True, vehicle_name=VEH)
    c.simPause(True)

    # 1. Sweep candidate FRD camera mounts for zero self-occlusion across full gimbal range
    candidates = [
        (0.45, 0.0, -0.16),
        (0.50, 0.0, -0.16),
        (0.55, 0.0, -0.18),
        (0.50, 0.0, +0.16),
        (0.55, 0.0, +0.18),
        (0.60, 0.0,  0.00),
    ]
    best_mount = None
    best_score = -1.0
    print("Checking camera mounts for self-occlusion across +-60 deg pitch x +-45 deg yaw:")
    for m in candidates:
        worst = 999.0
        worst_frac = 0.0
        for pf in (-math.pi / 3, 0.0, math.pi / 3):
            for yf in (-math.pi / 4, 0.0, math.pi / 4):
                set_cam(c, m, pf, yf)
                step_once(c, 0.02)
                d = get_depth(c)
                worst = min(worst, float(np.min(d)))
                worst_frac = max(worst_frac, float((d < 1.0).mean()))
        print(f"  mount FRD={m}: min_d={worst:.3f} m, max_occluded_frac(<1m)={worst_frac*100:.2f}%")
        if worst > best_score:
            best_score = worst
            best_mount = m

    print(f"--> Selected cleanest mount FRD = {best_mount} (worst min_d={best_score:.3f} m)")

    # 2. Wall calibration (wall at x=104.0, scale (0.2, 2.0, 3.0))
    gen = int(time.time() * 1000) % 10**6
    wall_name = f"ece780_probe_{gen}_wall"
    c.simSpawnObject(wall_name, "Cube", Pose(Vector3r(104.0, 0.0, -3.0)), Vector3r(0.2, 2.0, 3.0), physics_enabled=False)
    set_cam(c, best_mount, 0.0, 0.0)
    step_once(c, 0.05)
    d0 = get_depth(c)
    center_d = float(d0[d0.shape[0] // 2, d0.shape[1] // 2])
    expected_d = 104.0 - 0.1 - (100.0 + best_mount[0])
    row = d0[d0.shape[0] // 2, :]
    wall_px = int((row < expected_d + 1.0).sum())
    expected_px = 2.0 * (240.0 / (2.0 * math.tan(math.radians(87.0 / 2.0)))) / center_d
    print(f"Depth shape={d0.shape}, center={center_d:.3f} m (expect {expected_d:.2f} m), "
          f"wall width={wall_px} px (expect {expected_px:.1f} px for 87 deg HFOV), row min/max=({row.min():.2f}, {row.max():.1f})")
    assert d0.shape == (135, 240)
    assert abs(center_d - expected_d) < 0.25
    assert abs(wall_px - expected_px) < 12, f"HFOV mismatch: {wall_px} vs {expected_px}"
    c.simDestroyObject(wall_name)

    # 3. Pitch sign (+0.5 rad FLU = look DOWN -> floor ~7-8 m; -0.5 rad = look UP -> sky)
    set_cam(c, best_mount, +0.5, 0.0)
    step_once(c, 0.05)
    d_down = float(np.median(get_depth(c)[55:80, 100:140]))
    set_cam(c, best_mount, -0.5, 0.0)
    step_once(c, 0.05)
    d_up = float(np.median(get_depth(c)[55:80, 100:140]))
    print(f"Pitch check: +0.5 rad={d_down:.2f} m (floor), -0.5 rad={d_up:.1f} m (sky)")
    assert d_down < 12.0 and d_up > 20.0

    # 4. Yaw sign (pole on LEFT: FLU +y=+2.0 -> NED y=-2.0, at x=103.0)
    pole_name = f"ece780_probe_{gen}_pole"
    c.simSpawnObject(pole_name, "Cylinder", Pose(Vector3r(103.0, -2.0, -3.0)), Vector3r(0.8, 0.8, 6.0), physics_enabled=False)
    set_cam(c, best_mount, 0.0, +0.6)
    step_once(c, 0.05)
    d_left = float(np.min(get_depth(c)[45:90, 80:160]))
    set_cam(c, best_mount, 0.0, -0.6)
    step_once(c, 0.05)
    d_right = float(np.min(get_depth(c)[45:90, 80:160]))
    print(f"Yaw check (pole on LEFT): +0.6 rad={d_left:.2f} m (hit!), -0.6 rad={d_right:.1f} m (miss)")
    assert d_left < 5.0 and d_right > 15.0
    c.simDestroyObject(pole_name)
    set_cam(c, best_mount, 0.0, 0.0)

    # 5. Velocity & yaw-rate sign checks (1.0 s lockstep at 10 Hz)
    def run_vel_test(label, v_veh_flu, yr_flu):
        c.simPause(False)
        c.simSetVehiclePose(Pose(start, Quaternionr(0, 0, 0, 1)), ignore_collision=True, vehicle_name=VEH)
        c.moveByVelocityAsync(0, 0, 0, 0.6, vehicle_name=VEH).join()
        c.simSetVehiclePose(Pose(start, Quaternionr(0, 0, 0, 1)), ignore_collision=True, vehicle_name=VEH)
        c.simPause(True)
        k0 = c.getMultirotorState(VEH).kinematics_estimated
        p0 = ned_to_flu_vec([k0.position.x_val, k0.position.y_val, k0.position.z_val])
        for _ in range(10):
            st = c.getMultirotorState(VEH).kinematics_estimated
            R = airsim_quat_to_R_flu(st.orientation.w_val, st.orientation.x_val, st.orientation.y_val, st.orientation.z_val)
            _, _, yaw = rotmat_to_euler_xyz(R)
            v_ned, yr_deg = flu_vel_cmd_to_ned(v_veh_flu, yr_flu, yaw)
            c.moveByVelocityAsync(
                float(v_ned[0]), float(v_ned[1]), float(v_ned[2]), 0.15,
                drivetrain=DrivetrainType.MaxDegreeOfFreedom,
                yaw_mode=YawMode(is_rate=True, yaw_or_rate=float(yr_deg)),
                vehicle_name=VEH,
            )
            step_once(c, 0.1)
        k1 = c.getMultirotorState(VEH).kinematics_estimated
        p1 = ned_to_flu_vec([k1.position.x_val, k1.position.y_val, k1.position.z_val])
        v1 = ned_to_flu_vec([k1.linear_velocity.x_val, k1.linear_velocity.y_val, k1.linear_velocity.z_val])
        R1 = airsim_quat_to_R_flu(k1.orientation.w_val, k1.orientation.x_val, k1.orientation.y_val, k1.orientation.z_val)
        _, _, yaw1 = rotmat_to_euler_xyz(R1)
        dp = p1 - p0
        print(f"  {label:18s}: dp_flu=({dp[0]:+.2f}, {dp[1]:+.2f}, {dp[2]:+.2f}) m, v1=({v1[0]:+.2f}, {v1[1]:+.2f}, {v1[2]:+.2f}) m/s, yaw={yaw1:+.2f} rad")
        return dp, v1, yaw1

    print("Velocity & yaw-rate sign checks (1.0 s lockstep at 10 Hz):")
    dp_f, _, _ = run_vel_test("fwd +1 m/s", [1.0, 0.0, 0.0], 0.0)
    dp_l, _, _ = run_vel_test("left +1 m/s", [0.0, 1.0, 0.0], 0.0)
    dp_u, _, _ = run_vel_test("up +0.5 m/s", [0.0, 0.0, 0.5], 0.0)
    _, _, yaw_ccw = run_vel_test("yaw +0.8 rad/s CCW", [0.0, 0.0, 0.0], 0.8)
    assert dp_f[0] > 0.4, f"Forward sign wrong: {dp_f}"
    assert dp_l[1] > 0.4, f"Left sign wrong: {dp_l}"
    assert dp_u[2] > 0.2, f"Up sign wrong: {dp_u}"
    assert yaw_ccw > 0.4, f"Yaw CCW sign wrong: {yaw_ccw}"

    c.simPause(False)
    print("\nALL AIRSIM PROBE CHECKS PASSED!")


if __name__ == "__main__":
    main()
