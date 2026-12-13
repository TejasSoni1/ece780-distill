"""Student observation builder (DiffPhysDrone-style inputs), built from the teacher task's tensors.

Depth  [N,1,12,16] in [0,1]:
  d = depth_range_pixels (metres/10, {-1} U [0.02,1]; 1.0 = no hit / >= 10 m, -1 = closer than 0.2 m)
  D = 10*d metres; near/invalid (-1) -> 0.3 m (treated as "very close", conservative); clamp to [0.3, 10]
  inverted, linear in depth: y = (10 - D) / (10 - 0.3) in [0, 1]  (0 = far / no hit, 1 = 0.3 m)
  adaptive max-pool 135x240 -> 12x16, so each cell keeps its NEAREST obstacle.
  (A 1/D inversion was tried first: everything beyond ~2 m mapped to < 0.1 and mid-range obstacles
  vanished at 12x16 -- see distill_runs/figs/phase6/depth_samples_invD.png -- so linear inversion is used.)
State  [N,12], all in the BODY frame (full robot orientation, from obs_dict):
  0:3   body linear velocity [m/s]
  3:6   gravity direction (unit vector of world -z) in body frame
  6:9   unit vector to goal in body frame
  9     distance to goal / 10, clipped to [0, 1.5]
  10    ACTUAL camera pitch / (pi/3)      (servo state, obs_dict camera_orientation[:,0,1])
  11    ACTUAL camera yaw   / (pi/4)      (obs_dict camera_orientation[:,0,2])
"""
import math

import torch
import torch.nn.functional as F

DEPTH_HW = (12, 16)
STATE_DIM = 12
NEAR_M, FAR_M = 0.3, 10.0
MAX_RANGE_M = 10.0  # teacher camera max_range (src/config/sensor/sensor_config.py:18)


def depth_to_student(depth_norm):
    """depth_norm: [N,1,H,W] or [N,H,W] teacher depth (metres/10). Returns [N,1,12,16] in [0,1]."""
    d = depth_norm if depth_norm.dim() == 4 else depth_norm.unsqueeze(1)
    D = d * MAX_RANGE_M
    D = torch.where(d < 0, torch.full_like(D, NEAR_M), D).clamp(NEAR_M, FAR_M)
    y = (FAR_M - D) / (FAR_M - NEAR_M)
    return F.adaptive_max_pool2d(y, DEPTH_HW)


def quat_rotate_inverse(q, v):
    """q: [N,4] (x,y,z,w), v: [N,3] -> R(q)^T v."""
    q_w = q[:, 3:4]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * (q_vec * v).sum(-1, keepdim=True) * 2.0
    return a - b + c


class StudentObsBuilder:
    def __init__(self, task):
        self.task = task
        self.od = task.obs_dict
        n = task.sim_env.num_envs
        self.g_world = torch.tensor([0.0, 0.0, -1.0], device=task.device).expand(n, 3)

    def build(self, pos=None, tgt=None):
        """Current student obs from the env state. pos/tgt override robot position/target (rarely needed)."""
        od = self.od
        q = od["robot_orientation"]
        pos = od["robot_position"] if pos is None else pos
        tgt = self.task.target_position if tgt is None else tgt
        goal_b = quat_rotate_inverse(q, tgt - pos)
        dist = goal_b.norm(dim=-1, keepdim=True)
        state = torch.cat([
            od["robot_body_linvel"],
            quat_rotate_inverse(q, self.g_world),
            goal_b / dist.clamp_min(1e-6),
            (dist / 10.0).clamp(0.0, 1.5),
            od["camera_orientation"][:, 0, 1:2] / (math.pi / 3.0),
            od["camera_orientation"][:, 0, 2:3] / (math.pi / 4.0),
        ], dim=-1)
        depth = depth_to_student(od["depth_range_pixels"][:, 0])
        return depth, state
