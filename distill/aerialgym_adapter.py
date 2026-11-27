"""Adapter: NTNU NavigationActiveCameraTask (Aerial Gym / Isaac Gym) -> distill/interface.py contract.

!!! UNTESTED DRAFT. Written on a machine that cannot run Isaac Gym (Blackwell). It follows the code paths read in
!!! active-perception-RL-navigation @ 051f59c (see AERIAL_GYM_PLAN.md). Verify on the sim box before trusting it:
!!!   1) obs["state"]/["dce"] == task_obs["observations"][:, :21]/[:, 21:]
!!!   2) teacher(*teacher_inputs(obs)) == SF policy on task_obs (teacher/check_against_sf.py covers the network)
!!!   3) exploration captured BEFORE the reset zeroes the map (compare with a manual read at a known done step)

Usage (run from the active-perception repo root so `src`/`rl_training` import; put this project on PYTHONPATH):
    import isaacgym  # noqa  (must precede torch)
    from distill.aerialgym_adapter import make_ap_env
    env = make_ap_env(n_obstacles=30, num_envs=128, headless=True, seed=0)
"""
from __future__ import annotations

import importlib
from typing import Dict

import torch

ENV_CFG_BY_OBST = {
    10: ("src.config.env.env_active_camera_with_10obstacles", "EnvActiveCameraWith10ObstaclesCfg"),
    20: ("src.config.env.env_active_camera_with_20obstacles", "EnvActiveCameraWith20ObstaclesCfg"),
    30: ("src.config.env.env_active_camera_with_30obstacles", "EnvActiveCameraWith30ObstaclesCfg"),
    # 0 obstacles: no config ships upstream; create src/config/env/env_active_camera_with_0obstacles.py (copy of the
    # 10-obstacle file with num_assets=0 or include_asset_type["objects"]=False) and register it here.
    "train": ("src.config.env.env_active_camera_with_obstacles", "EnvActiveCameraWithObstaclesCfg"),
}


class AerialGymNavAdapter:
    def __init__(self, task, return_sampled_latent: bool = True):
        self.task = task
        self.num_envs = task.num_envs
        self.task.task_config.vae_config.return_sampled_latent = return_sampled_latent  # see PLAN §4.3
        if hasattr(self.task, "vae_model") and hasattr(self.task.vae_model, "config"):
            self.task.vae_model.config.return_sampled_latent = return_sampled_latent
        self._explo_box = torch.zeros(self.num_envs, device=task.device)
        self._explo_bounds = torch.zeros(self.num_envs, device=task.device)
        # capture exploration right before finished envs get reset (reset zeroes the occupancy map)
        orig = task.sim_env.post_reward_calculation_step

        def wrapped():
            self._capture_exploration()
            return orig()
        task.sim_env.post_reward_calculation_step = wrapped

    def _capture_exploration(self):
        od = self.task.obs_dict
        occ = od["occupancy_map"]                                  # (N,121,81,61), 0 unknown / 1 free / 2 occupied
        known = occ > 0
        self._explo_box[:] = known.float().mean(dim=(1, 2, 3))      # code's definition (whole 12x8x6 m box)
        # paper's definition: known voxels inside this episode's env bounds / voxels inside bounds
        n, X, Y, Z = occ.shape
        cfg = self.task.task_config
        dev = occ.device
        xs = torch.linspace(cfg.min_value_x, cfg.max_value_x, X, device=dev)
        ys = torch.linspace(cfg.min_value_y, cfg.max_value_y, Y, device=dev)
        zs = torch.linspace(cfg.min_value_z, cfg.max_value_z, Z, device=dev)
        lo, hi = od["env_bounds_min"], od["env_bounds_max"]
        mx = (xs[None] >= lo[:, 0:1]) & (xs[None] <= hi[:, 0:1])
        my = (ys[None] >= lo[:, 1:2]) & (ys[None] <= hi[:, 1:2])
        mz = (zs[None] >= lo[:, 2:3]) & (zs[None] <= hi[:, 2:3])
        inside = mx[:, :, None, None] & my[:, None, :, None] & mz[:, None, None, :]
        self._explo_bounds[:] = (known & inside).sum(dim=(1, 2, 3)).float() / inside.sum(dim=(1, 2, 3)).clamp_min(1)

    def _obs(self, task_obs) -> Dict[str, torch.Tensor]:
        o = task_obs["observations"]
        depth = self.task.obs_dict["depth_range_pixels"]           # (N, n_cams=1, 135, 240), /10 m, -1 near
        return {"state": o[:, :21], "dce": o[:, 21:85], "grid": task_obs["observations_map"],
                "depth": depth[:, :1]}

    def reset(self):
        task_obs, *_ = self.task.reset()
        return self._obs(task_obs)

    def step(self, action_raw: torch.Tensor):
        task_obs, rew, term, trunc, infos = self.task.step(action_raw)
        info = {"successes": infos["successes"].bool(), "crashes": infos["crashes"].bool(),
                "timeouts": infos["timeouts"].bool(), "exploration": self._explo_bounds.clone(),
                "exploration_box": self._explo_box.clone(), "reward": rew}
        return self._obs(task_obs), term.bool(), trunc.bool(), info


def make_ap_env(n_obstacles=30, num_envs=128, headless=True, seed=0, return_sampled_latent=True):
    from aerial_gym.registry.env_registry import env_config_registry
    from aerial_gym.registry.robot_registry import robot_registry
    from aerial_gym.registry.task_registry import task_registry
    from aerial_gym.robots.base_multirotor import BaseMultirotor
    from src.config.robot.active_camera_quad_config import LMF2ActiveCameraCfg
    from src.config.task.navigation_active_camera_task_config import task_config
    from src.task.navigation_active_camera_task import NavigationActiveCameraTask

    mod, cls = ENV_CFG_BY_OBST[n_obstacles]
    env_cfg = getattr(importlib.import_module(mod), cls)
    env_config_registry.register("env_active_camera_with_obstacles", env_cfg)
    task_registry.register_task("navigation_active_camera_task", NavigationActiveCameraTask, task_config)
    robot_registry.register("active_camera_quadrotor", BaseMultirotor, LMF2ActiveCameraCfg)
    torch.manual_seed(seed)
    task = task_registry.make_task("navigation_active_camera_task", seed=seed, num_envs=num_envs, headless=headless)
    return AerialGymNavAdapter(task, return_sampled_latent)
