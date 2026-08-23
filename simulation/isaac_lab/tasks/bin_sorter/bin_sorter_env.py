"""DirectRLEnv port of sim_env/bin_picking_env.py + sim_env/rewards.py: dual-arm reach/grasp/lift
of object_0 above the bin floor. Batched across num_envs the same way tasks/pick_place/
pick_place_env.py is -- see that file's module docstring for the general MuJoCo->PhysX batching
approach shared by both.
"""

from __future__ import annotations

import pathlib

import torch
import yaml

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv

from isaac_lab.assets.humanoid_robot import arm_joint_names, ee_body_name, gripper_joint_names

from .bin_sorter_env_cfg import BinSorterEnvCfg


class BinSorterEnv(DirectRLEnv):
    cfg: BinSorterEnvCfg

    def __init__(self, cfg: BinSorterEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        with open(cfg.config_path, encoding="utf-8") as f:
            self.task_cfg = yaml.safe_load(f)
        self._r = self.task_cfg["reward"]

        self.arms = self.task_cfg["active_arms"]
        self.n_arms = len(self.arms)
        self.robot: Articulation = self.scene["robot"]
        self.object_0: RigidObject = self.scene["object_0"]

        arm_joints = [n for side in self.arms for n in arm_joint_names(side)]
        gripper_joints = [n for side in self.arms for n in gripper_joint_names(side)[:1]]  # finger1 driven; finger2 mirrors
        self._arm_joint_ids, _ = self.robot.find_joints(arm_joints)
        self._n_arm_joints_per_arm = 4
        self._finger1_ids, _ = self.robot.find_joints([gripper_joint_names(s)[0] for s in self.arms])
        self._finger2_ids, _ = self.robot.find_joints([gripper_joint_names(s)[1] for s in self.arms])
        self._ee_body_ids, _ = self.robot.find_bodies([ee_body_name(s) for s in self.arms])

        self._arm_lo = self.robot.data.joint_limits[0, self._arm_joint_ids, 0]
        self._arm_hi = self.robot.data.joint_limits[0, self._arm_joint_ids, 1]
        self._finger_lo = self.robot.data.joint_limits[0, self._finger1_ids, 0]
        self._finger_hi = self.robot.data.joint_limits[0, self._finger1_ids, 1]

        scene_cfg = self.task_cfg["scene"]
        self._bin_center = torch.tensor(scene_cfg["bin_center_xy"], device=self.device)
        self._bin_floor_z = scene_cfg["bin_floor_z"]
        self._bin_half_w, self._bin_half_d = scene_cfg["bin_inner_half_extents"]

        n = self.num_envs
        self._has_touched = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._has_grasped = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._grasp_hold_count = torch.zeros(n, dtype=torch.long, device=self.device)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        n_arm_total = len(self._arm_joint_ids)
        arm_action = torch.clamp(actions[:, :n_arm_total], -1.0, 1.0)
        self._arm_target = self._arm_lo + (arm_action + 1.0) * 0.5 * (self._arm_hi - self._arm_lo)
        gripper_action = torch.clamp(actions[:, n_arm_total:n_arm_total + self.n_arms], -1.0, 1.0)
        self._gripper_target = self._finger_lo + (gripper_action + 1.0) * 0.5 * (self._finger_hi - self._finger_lo)

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._arm_target, joint_ids=self._arm_joint_ids)
        self.robot.set_joint_position_target(self._gripper_target, joint_ids=self._finger1_ids)
        # finger2 mechanically mirrors finger1 (URDF has no mimic-joint primitive; the MuJoCo layer
        # added an <equality joint> for this -- PhysX equivalent is just driving both joints to the
        # same target directly, since there's no real mechanical coupling to simulate either way).
        self.robot.set_joint_position_target(self._gripper_target, joint_ids=self._finger2_ids)

    def _ee_pos(self) -> torch.Tensor:
        """(num_envs, n_arms, 3) -- gripper_base_link position per arm. Faithful port would average
        the two fingertip collision geoms (bin_picking_env.py's own v6 fix, see that file's
        docstring) via a body-frame offset; using the gripper_base_link body origin directly here
        as the simpler starting point since Isaac Lab has no equivalent to MuJoCo's geom_xpos
        lookup without adding named frames -- revisit if the same 1-2cm-understated-proximity issue
        shows up in training."""
        return self.robot.data.body_pos_w[:, self._ee_body_ids, :]

    def _ee_pos_local(self) -> torch.Tensor:
        """Env-relative frame, matching _object_pos()'s convention. Distance/reward math must use
        this, not the raw world-frame _ee_pos(), or every env's distance is off by that env's own
        origin offset -- with num_envs in the thousands spread across an env_spacing grid, that
        offset dwarfs the actual EE-to-object distance and makes the reward signal essentially
        uncorrelated with policy behavior (this exact bug was caught in the sibling touch_cube
        task's first training run: ep_rew_mean ~-27800 with zero learning progress)."""
        return self._ee_pos() - self.scene.env_origins.unsqueeze(1)

    def _object_pos(self) -> torch.Tensor:
        return self.object_0.data.root_pos_w - self.scene.env_origins

    def _contact_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-arm (touched_f1, touched_f2), shape (num_envs, n_arms). Faithful port needs a
        ContactSensor per finger body vs. object_0; stubbed to all-False here so the env is
        runnable end-to-end without a sensor config decision baked in -- wire up
        isaaclab.sensors.ContactSensor on each `{side}_gripper_finger{1,2}_link` body vs. object_0
        and replace this with the real contact query before training, since touch_bonus/grasp_bonus
        (the two milestone rewards this task's whole reward design is anchored on) depend on it."""
        shape = (self.num_envs, self.n_arms)
        return torch.zeros(shape, dtype=torch.bool, device=self.device), torch.zeros(shape, dtype=torch.bool, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        object_pos = self._object_pos()
        dx = (object_pos[:, 0] - self._bin_center[0]).abs() - self._bin_half_w
        dy = (object_pos[:, 1] - self._bin_center[1]).abs() - self._bin_half_d
        margin = self.task_cfg["failure"]["out_of_bin_margin_m"]
        knocked_out = (dx > margin) | (dy > margin)

        terminated = knocked_out | (self._grasp_hold_count >= self.task_cfg["success"]["hold_steps"])
        truncated = self.episode_length_buf >= self.max_episode_length
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        r = self._r
        n = self.num_envs
        object_pos = self._object_pos()
        ee_pos = self._ee_pos_local()
        height_above_floor = object_pos[:, 2] - self._bin_floor_z

        touched_f1, touched_f2 = self._contact_state()
        is_grasped = (touched_f1 & touched_f2).any(dim=-1)
        is_touching = touched_f1.any(dim=-1) | touched_f2.any(dim=-1)

        just_touched = is_touching & (~self._has_touched)
        self._has_touched |= just_touched
        just_grasped = is_grasped & (~self._has_grasped)
        self._has_grasped |= just_grasped

        dists = torch.linalg.norm(ee_pos - object_pos.unsqueeze(1), dim=-1)  # (n, n_arms)
        min_dist = dists.min(dim=-1).values

        reward = r["distance_weight"] * min_dist + r["step_penalty"]
        reward += torch.where(just_touched, r["touch_bonus"], torch.zeros(n, device=self.device))
        reward += torch.where(just_grasped, r["grasp_bonus"], torch.zeros(n, device=self.device))
        reward += torch.where(is_grasped, r["lift_bonus_weight"] * height_above_floor.clamp(min=0.0), torch.zeros(n, device=self.device))

        dx = (object_pos[:, 0] - self._bin_center[0]).abs() - self._bin_half_w
        dy = (object_pos[:, 1] - self._bin_center[1]).abs() - self._bin_half_d
        margin = self.task_cfg["failure"]["out_of_bin_margin_m"]
        knocked_out = (dx > margin) | (dy > margin)
        reward += torch.where(knocked_out, r["knockout_penalty"], torch.zeros(n, device=self.device))

        held = is_grasped & (height_above_floor > self.task_cfg["success"]["lift_height_m"])
        self._grasp_hold_count = torch.where(held, self._grasp_hold_count + 1, torch.zeros_like(self._grasp_hold_count))

        return reward

    def _get_observations(self) -> dict:
        obs = torch.cat(
            [
                self.robot.data.joint_pos[:, self._arm_joint_ids],
                self.robot.data.joint_vel[:, self._arm_joint_ids],
                self.robot.data.joint_pos[:, self._finger1_ids],
                self._ee_pos_local().flatten(start_dim=1),
                self._object_pos(),
                torch.ones(self.num_envs, 1, device=self.device),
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
        one_arm_pose = torch.tensor(
            [ready["shoulder_yaw"], ready["shoulder_pitch"], ready["shoulder_roll"], ready["elbow"]],
            device=self.device,
        )
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_pos[:, self._arm_joint_ids] = one_arm_pose.repeat(self.n_arms)
        joint_pos[:, self._finger1_ids] = self._finger_hi  # start open
        joint_pos[:, self._finger2_ids] = self._finger_hi
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self._has_touched[env_ids] = False
        self._has_grasped[env_ids] = False
        self._grasp_hold_count[env_ids] = 0

        curriculum = self.task_cfg.get("curriculum", {})
        pos = torch.zeros(n, 3, device=self.device)
        if curriculum.get("enabled", False):
            side_is_left = torch.rand(n, device=self.device) < 0.5
            targets = curriculum["targets"]
            left_t = torch.tensor(targets["left"], device=self.device)
            right_t = torch.tensor(targets["right"], device=self.device)
            target = torch.where(side_is_left.unsqueeze(-1), left_t, right_t)
            radius = curriculum["spawn_radius_m"]
            offset_xy = (torch.rand(n, 2, device=self.device) * 2 - 1) * radius
            pos[:, :2] = target[:, :2] + offset_xy
            pos[:, 2] = target[:, 2]
        else:
            pos[:, 0] = self._bin_center[0]
            pos[:, 1] = self._bin_center[1]
            pos[:, 2] = self._bin_floor_z + 0.02

        pos_w = pos + self.scene.env_origins[env_ids]
        quat = torch.zeros(n, 4, device=self.device)
        quat[:, 0] = 1.0
        self.object_0.write_root_pose_to_sim(torch.cat([pos_w, quat], dim=-1), env_ids=env_ids)
        self.object_0.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), env_ids=env_ids)
