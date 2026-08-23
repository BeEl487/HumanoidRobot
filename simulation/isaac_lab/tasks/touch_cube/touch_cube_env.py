"""DirectRLEnv for the minimal touch-the-cube task. See touch_cube_env_cfg.py and
isaac_lab/config/touch_cube_env.yaml for why this task exists and its tunables.

Deliberately much simpler than PickPlaceEnv: single milestone (touch), no suction/attach state
machine, no curriculum. Not a subclass of PickPlaceEnv -- little enough shared logic that
inheriting would just obscure what's actually happening for a task meant to be easy to read
end-to-end while validating the pipeline.
"""

from __future__ import annotations

import yaml
import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv

from isaac_lab.assets.humanoid_robot import arm_joint_names, ee_body_name

from .touch_cube_env_cfg import TouchCubeEnvCfg


class TouchCubeEnv(DirectRLEnv):
    cfg: TouchCubeEnvCfg

    def __init__(self, cfg: TouchCubeEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        with open(cfg.config_path, encoding="utf-8") as f:
            self.task_cfg = yaml.safe_load(f)
        self._r = self.task_cfg["reward"]

        self.side = self.task_cfg["active_arm"]
        self.robot: Articulation = self.scene["robot"]
        self.cube: RigidObject = self.scene["cube"]

        self._arm_joint_ids, _ = self.robot.find_joints(arm_joint_names(self.side))
        self._ee_body_id, _ = self.robot.find_bodies(ee_body_name(self.side))
        self._arm_lo = self.robot.data.joint_limits[0, self._arm_joint_ids, 0]
        self._arm_hi = self.robot.data.joint_limits[0, self._arm_joint_ids, 1]

        scene_cfg = self.task_cfg["scene"]
        self._cube_spawn_center = torch.tensor(scene_cfg["cube_spawn_center"], device=self.device)
        self._cube_spawn_radius = scene_cfg["cube_spawn_radius_m"]
        self._cube_height = scene_cfg["cube_height_m"]
        self._touch_distance = self.task_cfg["touch_distance_m"]

        n = self.num_envs
        self._has_touched = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._prev_action = torch.zeros(n, cfg.action_space, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        action = torch.clamp(actions, -1.0, 1.0)
        self._arm_target = self._arm_lo + (action + 1.0) * 0.5 * (self._arm_hi - self._arm_lo)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._arm_target, joint_ids=self._arm_joint_ids)

    def _ee_pos(self) -> torch.Tensor:
        """World frame -- body_pos_w's natural frame. Callers comparing against a local-frame
        quantity (e.g. _cube_pos()) must subtract self.scene.env_origins themselves; see
        _ee_pos_local()."""
        return self.robot.data.body_pos_w[:, self._ee_body_id[0], :]

    def _ee_pos_local(self) -> torch.Tensor:
        """Env-relative frame, matching _cube_pos()'s convention. Distance/reward math must use
        this, not the raw world-frame _ee_pos(), or every env's distance is off by that env's own
        origin offset -- with num_envs in the thousands spread across an env_spacing grid, that
        offset dwarfs the actual EE-to-cube distance and makes the reward signal essentially
        uncorrelated with policy behavior (confirmed: this bug produced ep_rew_mean ~-27800 with
        zero learning progress across a full training run before being caught)."""
        return self._ee_pos() - self.scene.env_origins

    def _cube_pos(self) -> torch.Tensor:
        return self.cube.data.root_pos_w - self.scene.env_origins

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        dist = torch.linalg.norm(self._ee_pos_local() - self._cube_pos(), dim=-1)
        terminated = dist <= self._touch_distance
        truncated = self.episode_length_buf >= self.max_episode_length
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        r = self._r
        n = self.num_envs
        dist = torch.linalg.norm(self._ee_pos_local() - self._cube_pos(), dim=-1)

        just_touched = (dist <= self._touch_distance) & (~self._has_touched)
        self._has_touched |= just_touched

        reward = torch.full((n,), r["step_penalty"], device=self.device)
        reward += r["distance_weight"] * dist
        reward += torch.where(just_touched, r["touch_bonus"], torch.zeros(n, device=self.device))

        wasted_motion = torch.linalg.norm(self._actions - self._prev_action, dim=-1)
        reward += r["wasted_motion_weight"] * wasted_motion
        self._prev_action = self._actions.clone()

        return reward

    def _get_observations(self) -> dict:
        obs = torch.cat(
            [
                self.robot.data.joint_pos[:, self._arm_joint_ids],
                self.robot.data.joint_vel[:, self._arm_joint_ids],
                self._ee_pos_local(),
                self._cube_pos(),
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)

        ready = self.task_cfg["ready_pose_rad"]
        ready_pose = torch.tensor(
            [ready["shoulder_yaw"], ready["shoulder_pitch"], ready["shoulder_roll"], ready["elbow"]],
            device=self.device,
        )
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_pos[:, self._arm_joint_ids] = ready_pose
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self._has_touched[env_ids] = False
        self._prev_action[env_ids] = 0.0

        offset = (torch.rand(n, 2, device=self.device) * 2 - 1) * self._cube_spawn_radius
        pos = torch.zeros(n, 3, device=self.device)
        pos[:, :2] = self._cube_spawn_center + offset
        pos[:, 2] = self._cube_height
        pos_w = pos + self.scene.env_origins[env_ids]
        quat = torch.zeros(n, 4, device=self.device)
        quat[:, 0] = 1.0
        self.cube.write_root_pose_to_sim(torch.cat([pos_w, quat], dim=-1), env_ids=env_ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=env_ids)
