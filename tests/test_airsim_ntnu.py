"""CPU unit tests for the AirSim <-> Aerial Gym bridge, occupancy mapper, and real checkpoint inference."""
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from airsim_ntnu.frames import (
    CAM_HEIGHT,
    CAM_PITCH_LIMIT,
    CAM_WIDTH,
    CAM_YAW_LIMIT,
    CameraServo,
    airsim_quat_to_R_flu,
    build_student_state,
    build_teacher_state_21,
    euler_xyz_to_rotmat,
    flu_cam_angles_to_airsim_pry,
    flu_vel_cmd_to_ned,
    ned_pos_to_arena_flu,
    normalize_depth_m,
    rotmat_to_euler_xyz,
    transform_action,
)
from airsim_ntnu.occupancy_map import OccupancyMapper, benchmark_mapper
from airsim_ntnu.policies import make_agent


def test_frames_level_north_and_rotated():
    # Level hover facing north in AirSim: identity quaternion (w=1, x=0, y=0, z=0)
    R = airsim_quat_to_R_flu(1.0, 0.0, 0.0, 0.0)
    assert np.allclose(R, np.eye(3), atol=1e-6)
    s = build_student_state(
        pos_flu=np.array([0.0, 0.0, 0.0]),
        R_body_flu=R,
        vel_world_flu=np.array([1.0, 0.0, 0.0]),
        goal_flu=np.array([5.0, 0.0, 0.0]),
        cam_pitch=0.0,
        cam_yaw=0.0,
    )
    assert np.allclose(s[0:3], [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(s[3:6], [0.0, 0.0, -1.0], atol=1e-6)  # gravity in body
    assert np.allclose(s[6:9], [1.0, 0.0, 0.0], atol=1e-6)   # goal straight ahead
    assert math.isclose(float(s[9]), 0.5, abs_tol=1e-6)

    # Yaw +90 deg left (CCW from above = -90 deg in NED -> q_ned = (cos(-pi/4), 0, 0, sin(-pi/4)))
    q_ned_w = math.cos(-math.pi / 4.0)
    q_ned_z = math.sin(-math.pi / 4.0)
    R_left = airsim_quat_to_R_flu(q_ned_w, 0.0, 0.0, q_ned_z)
    roll, pitch, yaw = rotmat_to_euler_xyz(R_left)
    assert math.isclose(roll, 0.0, abs_tol=1e-6)
    assert math.isclose(pitch, 0.0, abs_tol=1e-6)
    assert math.isclose(yaw, math.pi / 2.0, abs_tol=1e-6)
    # Goal 5m north (+x world) should now be to the drone's RIGHT (-y body)
    s2 = build_student_state(np.zeros(3), R_left, np.zeros(3), np.array([5.0, 0.0, 0.0]), 0.0, 0.0)
    assert np.allclose(s2[6:9], [0.0, -1.0, 0.0], atol=1e-6)

    # Pitch nose down +20 deg in FLU (+y rotation): R_body[:,0] has z < 0, gravity has +x component
    R_pitch = euler_xyz_to_rotmat(0.0, math.radians(20.0), 0.0)
    assert R_pitch[2, 0] < 0.0
    r2, p2, y2 = rotmat_to_euler_xyz(R_pitch)
    assert math.isclose(p2, math.radians(20.0), abs_tol=1e-6)

    # Arena origin mapping
    origin = np.array([100.0, 0.0, -2.0])
    p_flu = ned_pos_to_arena_flu(np.array([96.0, -2.0, -3.0]), origin)
    assert np.allclose(p_flu, [-4.0, 2.0, 1.0], atol=1e-6)


def test_vel_and_cam_commands():
    # Drone facing north (yaw_flu=0), command +1 m/s forward, +0.5 m/s left, +0.2 m/s up, +1 rad/s CCW
    v_ned, yr_deg = flu_vel_cmd_to_ned(np.array([1.0, 0.5, 0.2]), 1.0, 0.0)
    assert np.allclose(v_ned, [1.0, -0.5, -0.2], atol=1e-6)
    assert math.isclose(yr_deg, -math.degrees(1.0), abs_tol=1e-6)

    # Camera angles: +pitch_flu (down), +yaw_flu (left) -> AirSim negative pitch (down), negative yaw (left)
    p_as, r_as, y_as = flu_cam_angles_to_airsim_pry(0.5, 0.3)
    assert math.isclose(p_as, -0.5) and math.isclose(r_as, 0.0) and math.isclose(y_as, -0.3)


def test_action_transform_and_servo():
    a = transform_action(np.array([2.0, 2.0, 2.0, 0.5, 1.0, -1.0]))
    assert math.isclose(float(np.linalg.norm(a[0:3])), 1.0, abs_tol=1e-5)
    assert math.isclose(float(a[3]), 0.5, abs_tol=1e-6)
    assert math.isclose(float(a[4]), CAM_PITCH_LIMIT, abs_tol=1e-6)
    assert math.isclose(float(a[5]), -CAM_YAW_LIMIT, abs_tol=1e-6)

    servo = CameraServo(tau=0.25, dt=0.1)
    p1, y1 = servo.step(CAM_PITCH_LIMIT, CAM_YAW_LIMIT)
    # Initial error pi/3 -> desired rate = (pi/3)/0.25 = 4*pi/3 > max_rate (2*pi/3) -> rate clamped!
    assert math.isclose(p1, (math.pi / 1.5) * 0.1, abs_tol=1e-6)
    for _ in range(30):
        p, y = servo.step(CAM_PITCH_LIMIT, -CAM_YAW_LIMIT)
    assert math.isclose(p, CAM_PITCH_LIMIT, abs_tol=1e-3)
    assert math.isclose(y, -CAM_YAW_LIMIT, abs_tol=1e-3)


def test_depth_normalization():
    d = np.array([[0.1, 0.5, 5.0, 12.0, np.inf]], dtype=np.float32)
    dn = normalize_depth_m(d)
    assert np.allclose(dn, [[-1.0, 0.05, 0.5, 1.0, 1.0]], atol=1e-6)


def test_occupancy_mapper_geometry_and_parity():
    # Wall at x = 2.0 m in front of camera at origin looking along +x
    depth = np.full((CAM_HEIGHT, CAM_WIDTH), 2.0, dtype=np.float32)
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    R = np.eye(3, dtype=np.float32)

    m_exact = OccupancyMapper(pixel_stride=1, n_free_steps=101)
    m_fast = OccupancyMapper(pixel_stride=2, n_free_steps=51)
    m_exact.update(depth, pos, R)
    m_fast.update(depth, pos, R)

    # Voxel at (x=1.0, y=0, z=0) -> idx (70, 40, 30) should be FREE (1)
    assert m_exact.grid[70, 40, 30] == 1
    assert m_fast.grid[70, 40, 30] == 1
    # Voxel at (x=2.0, y=0, z=0) -> idx (80, 40, 30) should be OCCUPIED (2)
    assert m_exact.grid[80, 40, 30] == 2
    assert m_fast.grid[80, 40, 30] == 2
    # Behind wall (x=3.0 -> idx 90) should remain UNKNOWN (0)
    assert m_exact.grid[90, 40, 30] == 0

    # Local 21^3 grid extracted at x=1.0 facing +x: wall at x=2.0 is +1.0 m ahead -> local idx (20, 10, 10)
    lg_exact = m_exact.extract_local_grid(np.array([1.0, 0.0, 0.0]), R)
    lg_fast = m_fast.extract_local_grid(np.array([1.0, 0.0, 0.0]), R)
    assert lg_exact[20, 10, 10] == 2.0
    assert lg_exact[10, 10, 10] == 1.0
    # Agreement between exact and fast mapper on the 21^3 local grid
    agree = float((lg_exact == lg_fast).mean())
    assert agree > 0.99, f"fast vs exact local grid agreement too low: {agree:.4f}"

    # When drone is yawed +90 deg left (facing +y), the wall at x=+2.0 is to its RIGHT (-y body -> idx (10, 0, 10))
    R_left = euler_xyz_to_rotmat(0.0, 0.0, math.pi / 2.0)
    lg_rot = m_exact.extract_local_grid(np.array([1.0, 0.0, 0.0]), R_left)
    assert lg_rot[10, 0, 10] == 2.0

    explo_b, explo_all = m_exact.exploration_fraction((-5.0, -3.0, -2.0), (5.0, 3.0, 2.0))
    assert 0.0 < explo_all < explo_b < 1.0


def test_real_checkpoints_step():
    depth = np.full((CAM_HEIGHT, CAM_WIDTH), 4.0, dtype=np.float32)
    pos = np.array([-4.5, 0.0, 0.0])
    R = np.eye(3)
    vel = np.zeros(3)
    ang = np.zeros(3)
    goal = np.array([5.0, 0.0, 0.0])
    prev = np.zeros(6)

    for key in ("teacher", "dagger_r4", "bc"):
        agent = make_agent(key, device="cpu")
        agent.reset()
        a_raw, a_phys, extras = agent.step(depth, pos, R, vel, ang, goal, 0.0, 0.0, np.eye(3), prev)
        assert a_raw.shape == (6,) and np.all(np.isfinite(a_raw))
        assert a_phys.shape == (6,) and np.all(np.isfinite(a_phys))
        assert float(np.linalg.norm(a_phys[:3])) <= 1.0 + 1e-5
        # With goal straight ahead (+x) and clear path (4m), all policies should command positive forward velocity!
        assert a_phys[0] > 0.3, f"{key} did not command forward motion toward open goal: a_phys={a_phys}"


if __name__ == "__main__":
    test_frames_level_north_and_rotated()
    test_vel_and_cam_commands()
    test_action_transform_and_servo()
    test_depth_normalization()
    test_occupancy_mapper_geometry_and_parity()
    test_real_checkpoints_step()
    print("ALL UNIT TESTS PASSED!")
    print("OccupancyMapper CPU benchmark:", benchmark_mapper())
