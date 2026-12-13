"""Frame conversions (AirSim NED/FRD <-> Aerial Gym FLU), observation builders, action transform, and camera servo.

Conventions verified against:
  - active-perception-RL-navigation (src/task/navigation_active_camera_task.py, src/sensors/warp/warp_sensor.py)
  - Eduardo's airsim/HANDOFF.md and distill/student_obs.py

Coordinate frames:
  - Aerial Gym world (ENU-like FLU): +x forward (north), +y left (west), +z up.
  - Aerial Gym body (FLU):           +x forward, +y left, +z up.
  - Aerial Gym vehicle frame V:      yaw-aligned with body, z aligned with world +z (gravity-aligned FLU).
  - AirSim world (NED):              +x north, +y east, +z down.
  - AirSim body (FRD):               +x forward, +y right, +z down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# Sign-flip matrix between NED/FRD and FLU: v_flu = S @ v_ned
S_NED_TO_FLU = np.diag([1.0, -1.0, -1.0])

# Camera mount in body frame: empirically verified zero self-occlusion on AirSim Quadrotor1
# across the full +-60 deg pitch x +-45 deg yaw gimbal range (0.00% occluded pixels vs 10-22% closer in).
CAM_MOUNT_FLU = np.array([0.60, 0.0, 0.0], dtype=np.float64)
CAM_MOUNT_FRD = np.array([0.60, 0.0, 0.0], dtype=np.float64)

# Camera limits & intrinsics
CAM_WIDTH = 240
CAM_HEIGHT = 135
CAM_HFOV_DEG = 87.0
CAM_MIN_RANGE = 0.2
CAM_MAX_RANGE = 10.0
CAM_PITCH_LIMIT = math.pi / 3.0   # +-60 deg
CAM_YAW_LIMIT = math.pi / 4.0     # +-45 deg
CAM_MAX_RATE = math.pi / 1.5      # 120 deg/s (warp_sensor.py: torch.pi/1.5)
MAX_SPEED = 1.0                   # m/s
MAX_YAWRATE = 1.0                 # rad/s (action_transformation_function: * 1.0)
CTL_DT = 0.1                      # 10 Hz


def ned_to_flu_vec(v_ned: np.ndarray) -> np.ndarray:
    """Convert a 3-vector (or (...,3) array) between NED/FRD and FLU (involution)."""
    v = np.asarray(v_ned, dtype=np.float64)
    out = v.copy()
    out[..., 1] = -out[..., 1]
    out[..., 2] = -out[..., 2]
    return out


flu_to_ned_vec = ned_to_flu_vec


def ned_pos_to_arena_flu(pos_ned: np.ndarray, origin_ned: np.ndarray) -> np.ndarray:
    """Map AirSim world NED position to arena-centered FLU coordinates ([-6,6] x [-4,4] x [-3,3])."""
    return ned_to_flu_vec(np.asarray(pos_ned, dtype=np.float64) - np.asarray(origin_ned, dtype=np.float64))


def arena_flu_to_ned_pos(pos_flu: np.ndarray, origin_ned: np.ndarray) -> np.ndarray:
    """Map arena-centered FLU coordinates to AirSim world NED position."""
    return np.asarray(origin_ned, dtype=np.float64) + flu_to_ned_vec(pos_flu)


def quat_wxyz_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 body-to-world rotation matrix."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def airsim_quat_to_R_flu(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """AirSim NED/FRD quaternion (w, x, y, z) -> FLU body-to-world rotation matrix R_flu = S @ R_ned @ S."""
    R_ned = quat_wxyz_to_rotmat(qw, qx, qy, qz)
    return S_NED_TO_FLU @ R_ned @ S_NED_TO_FLU


def rotmat_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """Intrinsic ZYX / extrinsic XYZ Euler angles (roll, pitch, yaw) matching Isaac Gym get_euler_xyz.
    R = Rz(yaw) @ Ry(pitch) @ Rx(roll). Returns angles in [-pi, pi]."""
    sinp = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = math.asin(sinp)
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


def euler_xyz_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll), matching Isaac Gym quat_from_euler_xyz(roll, pitch, yaw)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def yaw_rotmat(yaw: float) -> np.ndarray:
    """Vehicle-frame (yaw-only FLU) to world FLU rotation matrix Rz(yaw)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def normalize_depth_m(depth_m: np.ndarray, min_range: float = CAM_MIN_RANGE, max_range: float = CAM_MAX_RANGE) -> np.ndarray:
    """Convert metric DepthPlanar [H, W] (metres) to Aerial Gym normalized depth:
      d in [min_range/max_range, 1.0], with >= max_range / non-finite -> 1.0 and < min_range -> -1.0.
    Matches src/config/sensor/sensor_config.py and ros_inference/enjoy_robot_sim.py:223-224.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    d = np.where(np.isfinite(d), d, max_range)
    d_norm = np.clip(d, 0.0, max_range) / max_range
    d_norm = np.where(d < min_range, -1.0, d_norm)
    return d_norm.astype(np.float32)


def transform_action(a_raw: np.ndarray, max_speed: float = MAX_SPEED, max_yawrate: float = MAX_YAWRATE) -> np.ndarray:
    """Exact match to navigation_active_camera_task_config_example.py:action_transformation_function.

    Input:  a_raw (6,) policy output (pre-clamp or tanh in [-1,1]).
    Output: a_phys (6,) = [vx, vy, vz (vehicle FLU, |v|<=max_speed), yaw_rate (FLU rad/s), cam_pitch_tgt, cam_yaw_tgt].
    """
    a = np.clip(np.asarray(a_raw, dtype=np.float64), -1.0, 1.0).copy()
    v = a[0:3] * max_speed
    mag = float(np.linalg.norm(v))
    scale = min(1.0, max_speed / (mag + 1e-6))
    a[0:3] = v * scale
    a[3] = a[3] * max_yawrate
    a[4] = a[4] * CAM_PITCH_LIMIT
    a[5] = a[5] * CAM_YAW_LIMIT
    return a


def flu_vel_cmd_to_ned(v_veh_flu: np.ndarray, yaw_rate_flu: float, drone_yaw_flu: float) -> Tuple[np.ndarray, float]:
    """Convert vehicle-frame FLU velocity (m/s) + FLU yaw rate (rad/s, +CCW) to:
      (v_world_ned [vx, vy, vz] m/s, yaw_rate_ned_deg_s [+CW deg/s]) for AirSim moveByVelocityAsync.
    """
    v_world_flu = yaw_rotmat(drone_yaw_flu) @ np.asarray(v_veh_flu, dtype=np.float64)
    v_world_ned = flu_to_ned_vec(v_world_flu)
    yaw_rate_ned_deg = -math.degrees(float(yaw_rate_flu))
    return v_world_ned, yaw_rate_ned_deg


def flu_cam_angles_to_airsim_pry(pitch_flu: float, yaw_flu: float) -> Tuple[float, float, float]:
    """Convert FLU camera angles (+pitch = look down, +yaw = look left) to AirSim (pitch, roll, yaw) radians
    for `airsim.to_quaternion(pitch, roll, yaw)`.
    Since R_ned_cam = S @ (Rz(yaw_flu) @ Ry(pitch_flu)) @ S = Rz(-yaw_flu) @ Ry(-pitch_flu),
    both pitch and yaw negate into AirSim's convention (where negative pitch looks down, positive yaw looks right).
    """
    return (-float(pitch_flu), 0.0, -float(yaw_flu))


@dataclass
class CameraServo:
    """First-order pan-tilt servo emulator matching src/sensors/warp/warp_sensor.py:update."""
    tau: float = 0.25
    dt: float = CTL_DT
    pitch: float = 0.0
    yaw: float = 0.0

    def reset(self, pitch: float = 0.0, yaw: float = 0.0, tau: Optional[float] = None):
        self.pitch = float(np.clip(pitch, -CAM_PITCH_LIMIT, CAM_PITCH_LIMIT))
        self.yaw = float(np.clip(yaw, -CAM_YAW_LIMIT, CAM_YAW_LIMIT))
        if tau is not None:
            self.tau = float(tau)

    def step(self, target_pitch: float, target_yaw: float) -> Tuple[float, float]:
        rate_p = float(np.clip((target_pitch - self.pitch) / self.tau, -CAM_MAX_RATE, CAM_MAX_RATE))
        self.pitch = float(np.clip(self.pitch + rate_p * self.dt, -CAM_PITCH_LIMIT, CAM_PITCH_LIMIT))

        rate_y = float(np.clip((target_yaw - self.yaw) / self.tau, -CAM_MAX_RATE, CAM_MAX_RATE))
        self.yaw = float(np.clip(self.yaw + rate_y * self.dt, -CAM_YAW_LIMIT, CAM_YAW_LIMIT))
        return self.pitch, self.yaw

    def R_local_flu(self) -> np.ndarray:
        """Camera-to-body rotation matrix in FLU."""
        return euler_xyz_to_rotmat(0.0, self.pitch, self.yaw)


def build_student_state(
    pos_flu: np.ndarray,
    R_body_flu: np.ndarray,
    vel_world_flu: np.ndarray,
    goal_flu: np.ndarray,
    cam_pitch: float,
    cam_yaw: float,
) -> np.ndarray:
    """12-d student state vector in BODY frame FLU, matching distill/student_obs.py:StudentObsBuilder.build."""
    vel_body = R_body_flu.T @ np.asarray(vel_world_flu, dtype=np.float64)
    g_body = R_body_flu.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    goal_body = R_body_flu.T @ (np.asarray(goal_flu, dtype=np.float64) - np.asarray(pos_flu, dtype=np.float64))
    dist = float(np.linalg.norm(goal_body))
    goal_unit = goal_body / max(dist, 1e-6)
    dist_norm = float(np.clip(dist / 10.0, 0.0, 1.5))
    return np.concatenate([
        vel_body,
        g_body,
        goal_unit,
        [dist_norm, cam_pitch / CAM_PITCH_LIMIT, cam_yaw / CAM_YAW_LIMIT],
    ]).astype(np.float32)


def build_teacher_state_21(
    pos_flu: np.ndarray,
    R_body_flu: np.ndarray,
    vel_world_flu: np.ndarray,
    ang_vel_body_flu: np.ndarray,
    goal_flu: np.ndarray,
    prev_action_phys: np.ndarray,
    cam_pitch: float,
    cam_yaw: float,
) -> np.ndarray:
    """21-d non-visual teacher state vector, matching navigation_active_camera_task.py:process_obs_for_task."""
    roll, pitch, yaw = rotmat_to_euler_xyz(R_body_flu)
    R_veh = yaw_rotmat(yaw)
    vec_to_tgt = R_veh.T @ (np.asarray(goal_flu, dtype=np.float64) - np.asarray(pos_flu, dtype=np.float64))
    dist = float(np.linalg.norm(vec_to_tgt))
    unit_tgt = vec_to_tgt / max(dist, 1e-6)
    vel_body = R_body_flu.T @ np.asarray(vel_world_flu, dtype=np.float64)
    ang_body = np.asarray(ang_vel_body_flu, dtype=np.float64)
    prev_act = np.asarray(prev_action_phys, dtype=np.float64)
    return np.concatenate([
        unit_tgt,
        [dist, wrap_pi(roll), wrap_pi(pitch), 0.0],
        vel_body,
        ang_body,
        prev_act,
        [cam_pitch, cam_yaw],
    ]).astype(np.float32)
