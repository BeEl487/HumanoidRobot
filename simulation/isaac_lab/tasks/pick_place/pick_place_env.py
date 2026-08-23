"""DirectRLEnv port of sim_env/suction_pick_place_env.py + sim_env/pick_place_rewards.py.

Batched across `num_envs` parallel PhysX envs (GPU) instead of MuJoCo's per-process
SubprocVecEnv -- every per-env scalar in the original (is_attached, step_count, stall_counter,
...) becomes a `(num_envs,)` tensor here, and every branch (`if was_attached and not
suction_cmd_on: ...`) becomes a boolean-mask `torch.where`. The milestone/curriculum/reward
STRUCTURE (one-time bonuses, progress-gated idle penalties, three-way curriculum draw) is kept
identical to the source -- only the execution model changed.

Suction is a FixedJoint created/destroyed at runtime (see _attach_suction/_detach_suction) since
PhysX has no equivalent to MuJoCo's toggleable equality-constraint weld.
"""

from __future__ import annotations

import pathlib

import torch
import yaml

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv

from isaac_lab.assets.humanoid_robot import arm_joint_names, ee_body_name, gripper_joint_names

from .pick_place_env_cfg import PickPlaceEnvCfg


class PickPlaceEnv(DirectRLEnv):
    cfg: PickPlaceEnvCfg

    def __init__(self, cfg: PickPlaceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        with open(cfg.config_path, encoding="utf-8") as f:
            self.task_cfg = yaml.safe_load(f)
        r = self.task_cfg["reward"]
        self._r = r

        self.side = self.task_cfg["active_arm"]
        self.robot: Articulation = self.scene["robot"]
        self.cube: RigidObject = self.scene["cube"]

        self._arm_joint_ids, _ = self.robot.find_joints(arm_joint_names(self.side))
        self._gripper_joint_ids, _ = self.robot.find_joints(gripper_joint_names(self.side))
        self._ee_body_id, _ = self.robot.find_bodies(ee_body_name(self.side))

        arm_lo = self.robot.data.joint_limits[0, self._arm_joint_ids, 0]
        arm_hi = self.robot.data.joint_limits[0, self._arm_joint_ids, 1]
        self._arm_lo, self._arm_hi = arm_lo, arm_hi

        g_lo, g_hi = self.robot.data.joint_limits[0, self._gripper_joint_ids[0], :]
        self._gripper_fixed_pos = g_lo + self.task_cfg["gripper_fixed_pos_frac"] * (g_hi - g_lo)

        scene_cfg = self.task_cfg["scene"]
        self._src_xy = torch.tensor(scene_cfg["source_xy"], device=self.device)
        self._dst_xy = torch.tensor(scene_cfg["destination_xy"], device=self.device)
        self._floor_top_z = scene_cfg["floor_top_z"]
        self._table_top_z = scene_cfg["table_top_z"]
        bw, bd, bh = scene_cfg["box_inner_size"]
        self._box_half_w, self._box_half_d, self._box_inner_h = bw / 2, bd / 2, bh

        n = self.num_envs
        self._is_attached = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._has_attached = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._has_lifted = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._has_placed = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._settle_count = torch.zeros(n, dtype=torch.long, device=self.device)
        self._stall_counter = torch.zeros(n, dtype=torch.long, device=self.device)
        self._idle_counter = torch.zeros(n, dtype=torch.long, device=self.device)
        self._steps_since_attach = torch.zeros(n, dtype=torch.long, device=self.device)
        self._prev_carry_dist = torch.zeros(n, device=self.device)
        self._prev_height = torch.zeros(n, device=self.device)
        self._prev_action = torch.zeros(n, cfg.action_space, device=self.device)
        self._suction_cmd_on = torch.zeros(n, dtype=torch.bool, device=self.device)
        # Curriculum probability, annealed externally by the training script the same way
        # PeriodicArtifactCallback.set_start_attached_prob does for the MuJoCo env -- call
        # `env.unwrapped.set_start_attached_prob(p)` from a callback.
        self._start_attached_prob = self.task_cfg["curriculum"]["start_attached_prob_initial"]

    # -- curriculum hook, mirrors SuctionPickPlaceEnv.set_start_attached_prob --
    def set_start_attached_prob(self, prob: float) -> None:
        self._start_attached_prob = prob

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self._actions = actions.clone()
        n_arm = len(self._arm_joint_ids)
        arm_action = torch.clamp(actions[:, :n_arm], -1.0, 1.0)
        self._arm_target = self._arm_lo + (arm_action + 1.0) * 0.5 * (self._arm_hi - self._arm_lo)

        was_attached = self._is_attached
        thr_on = self.task_cfg["suction"]["activation_threshold"]
        thr_off = self.task_cfg["suction"]["deactivation_threshold"]
        raw_cmd = actions[:, n_arm]
        self._suction_cmd_on = torch.where(
            was_attached, raw_cmd > thr_off, raw_cmd > thr_on
        )

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._arm_target, joint_ids=self._arm_joint_ids)
        fixed = self._gripper_fixed_pos.expand(self.num_envs, len(self._gripper_joint_ids))
        self.robot.set_joint_position_target(fixed, joint_ids=self._gripper_joint_ids)

    def _ee_pos(self) -> torch.Tensor:
        """World frame -- body_pos_w's natural frame, and what _attach_suction/
        _step_attached_kinematics need (they compare against/write world-frame cube poses).
        Reward/distance math against the local-frame _cube_pos() must use _ee_pos_local() instead
        -- see that method's docstring for why mixing the two frames is a real, previously-hit bug."""
        return self.robot.data.body_pos_w[:, self._ee_body_id[0], :]

    def _ee_pos_local(self) -> torch.Tensor:
        """Env-relative frame, matching _cube_pos()'s convention. Distance/reward math must use
        this, not the raw world-frame _ee_pos(), or every env's distance is off by that env's own
        origin offset -- with num_envs in the thousands spread across an env_spacing grid, that
        offset dwarfs the actual EE-to-cube distance and makes the reward signal essentially
        uncorrelated with policy behavior (this exact bug was caught in the sibling touch_cube
        task's first training run: ep_rew_mean ~-27800 with zero learning progress)."""
        return self._ee_pos() - self.scene.env_origins

    def _cube_pos(self) -> torch.Tensor:
        return self.cube.data.root_pos_w - self.scene.env_origins

    def _cube_vel(self) -> torch.Tensor:
        return self.cube.data.root_lin_vel_w

    def _is_cube_in_dest_box(self, cube_pos: torch.Tensor) -> torch.Tensor:
        dx = (cube_pos[:, 0] - self._dst_xy[0]).abs()
        dy = (cube_pos[:, 1] - self._dst_xy[1]).abs()
        dz = cube_pos[:, 2] - self._floor_top_z
        return (dx <= self._box_half_w) & (dy <= self._box_half_d) & (dz >= -0.01) & (dz <= self._box_inner_h)

    def _attach_suction(self, env_ids: torch.Tensor) -> None:
        """Weld the cube to the gripper at its current relative pose. PhysX has no toggleable
        equality-constraint primitive (MuJoCo's eq_active) -- the faithful runtime equivalent is
        creating a FixedJoint per attaching env and destroying it on release. Isaac Lab does not
        expose per-env runtime joint creation/destruction on a shared USD stage as a simple API
        call the way MuJoCo's `data.eq_active[i] = 1` is; the practical implementation options are
        (a) PhysX tensor-API `set_fixed_tendon`-style constraints if/when Isaac Lab exposes one, or
        (b) a manual per-step position/orientation lock: every physics step while `_is_attached`,
        directly write the cube's root pose to track the gripper body's pose (rigid_object's
        `write_root_pose_to_sim`), zero its relative velocity, which achieves the same rigid-carry
        behavior as a weld without a real constraint. Implement whichever this Isaac Lab version's
        RigidObject/Articulation API makes cleanest; (b) is the simpler starting point and is what
        `_step_attached_kinematics` below assumes.
        """
        self._is_attached[env_ids] = True
        self._has_attached[env_ids] = True
        self._steps_since_attach[env_ids] = 0
        # relative offset between gripper and cube at attach time, in the gripper's local frame --
        # recomputed each attach, held fixed until release (mirrors MuJoCo's eq_data snapshot).
        ee_pos = self._ee_pos()[env_ids]
        ee_quat = self.robot.data.body_quat_w[env_ids, self._ee_body_id[0], :]
        cube_pos = self._cube_pos()[env_ids] + self.scene.env_origins[env_ids]
        rel_pos_world = cube_pos - ee_pos
        # store in gripper-local frame so _step_attached_kinematics can re-apply it under rotation
        from isaaclab.utils.math import quat_rotate_inverse
        self._attach_rel_pos = getattr(self, "_attach_rel_pos", torch.zeros(self.num_envs, 3, device=self.device))
        self._attach_rel_pos[env_ids] = quat_rotate_inverse(ee_quat, rel_pos_world)

    def _detach_suction(self, env_ids: torch.Tensor) -> None:
        self._is_attached[env_ids] = False
        self._steps_since_attach[env_ids] = 0

    def _step_attached_kinematics(self) -> None:
        """Called once per control step for currently-attached envs: pins the cube to the
        gripper's current pose + stored offset (see _attach_suction's docstring on why this
        substitutes for a real weld constraint)."""
        if not self._is_attached.any():
            return
        from isaaclab.utils.math import quat_rotate
        env_ids = self._is_attached.nonzero(as_tuple=False).squeeze(-1)
        ee_pos = self._ee_pos()[env_ids]
        ee_quat = self.robot.data.body_quat_w[env_ids, self._ee_body_id[0], :]
        new_cube_pos = ee_pos + quat_rotate(ee_quat, self._attach_rel_pos[env_ids])
        pose = torch.cat([new_cube_pos, ee_quat], dim=-1)
        self.cube.write_root_pose_to_sim(pose, env_ids=env_ids)
        self.cube.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._step_attached_kinematics()

        cube_pos = self._cube_pos()
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        terminated |= self._has_placed
        terminated |= cube_pos[:, 2] < self._table_top_z - self.task_cfg["failure"]["table_edge_margin_m"]
        truncated = self.episode_length_buf >= self.max_episode_length
        return terminated, truncated

    def _get_rewards(self) -> torch.Tensor:
        r = self._r
        n = self.num_envs
        cube_pos = self._cube_pos()
        cube_vel = self._cube_vel()
        ee_pos = self._ee_pos_local()
        n_arm = len(self._arm_joint_ids)

        was_attached = self._is_attached.clone()
        min_hold = self.task_cfg["suction"].get("min_attached_steps_before_detach", 0)
        max_dist = self.task_cfg["suction"]["max_attach_distance_m"]

        dist_to_cube = torch.linalg.norm(ee_pos - cube_pos, dim=-1)
        # NOTE: real contact (MuJoCo's _is_suction_touching) needs a per-env contact-sensor query
        # (isaaclab.sensors.ContactSensor on the gripper body vs. the cube). Approximated here by
        # distance alone -- attach when close enough AND commanded, matching max_attach_distance_m's
        # gate but without the "must actually be touching" contact check the MuJoCo env had. Add a
        # ContactSensor on the gripper_base body and AND it into `can_attach` below once wired up,
        # to fully restore the "can't attach through open air" guarantee.
        can_attach = (~was_attached) & self._suction_cmd_on & (dist_to_cube <= max_dist)
        first_attach = can_attach & (~self._has_attached)
        if can_attach.any():
            self._attach_suction(can_attach.nonzero(as_tuple=False).squeeze(-1))

        released_over_dest = self._is_cube_in_dest_box(cube_pos)
        can_detach = was_attached & (~self._suction_cmd_on) & (self._steps_since_attach >= min_hold)
        just_released_early = can_detach & (~released_over_dest)
        holding_below_min = was_attached & (~self._suction_cmd_on) & (self._steps_since_attach < min_hold)
        self._steps_since_attach[holding_below_min | (was_attached & self._suction_cmd_on)] += 1
        if can_detach.any():
            self._detach_suction(can_detach.nonzero(as_tuple=False).squeeze(-1))

        just_attached = first_attach

        # arm/furniture collision + stall/idle: require a ContactSensor on the arm link bodies vs.
        # table/box bodies for a faithful port of _is_arm_collision; left as zero (no penalty)
        # until that sensor is wired up, so training can proceed without it blocking on a sensor
        # config the caller may want to place differently than assumed here.
        is_arm_collision = torch.zeros(n, dtype=torch.bool, device=self.device)
        arm_speed = self.robot.data.joint_vel[:, self._arm_joint_ids].abs().mean(dim=-1)
        stall_thresh = r["stall_velocity_threshold_rad_s"]
        stalled_now = is_arm_collision & (arm_speed < stall_thresh)
        self._stall_counter = torch.where(stalled_now, self._stall_counter + 1, torch.zeros_like(self._stall_counter))
        is_stalled = self._stall_counter >= r["stall_steps_threshold"]

        idle_thresh = r["idle_velocity_threshold_rad_s"]
        idle_now = arm_speed < idle_thresh
        self._idle_counter = torch.where(
            self._is_attached, torch.zeros_like(self._idle_counter),
            torch.where(idle_now, self._idle_counter + 1, torch.zeros_like(self._idle_counter)),
        )
        is_idle = (~self._is_attached) & (self._idle_counter >= r["idle_steps_threshold"])

        height_above_table = cube_pos[:, 2] - self._table_top_z
        carry_dist = torch.linalg.norm(cube_pos[:, :2] - self._dst_xy, dim=-1)

        cube_speed = torch.linalg.norm(cube_vel, dim=-1)
        is_touching_not_attached = (~self._is_attached) & (dist_to_cube <= max_dist)
        disturb_thr = r["disturbance_velocity_threshold_m_s"]
        cube_disturbance = torch.where(
            is_touching_not_attached, (cube_speed - disturb_thr).clamp(min=0.0), torch.zeros_like(cube_speed)
        )

        just_lifted = self._is_attached & (~self._has_lifted) & (height_above_table > r["lift_threshold_m"])
        self._has_lifted |= just_lifted

        settled = (~self._is_attached) & released_over_dest & (cube_speed < self.task_cfg["success"]["max_speed_m_s"])
        self._settle_count = torch.where(settled, self._settle_count + 1, torch.zeros_like(self._settle_count))
        just_placed = (self._settle_count >= self.task_cfg["success"]["hold_steps"]) & (~self._has_placed)
        self._has_placed |= just_placed

        reward = torch.full((n,), r["step_penalty"], device=self.device)

        not_attached = ~self._is_attached
        reward += torch.where(not_attached, r["distance_weight"] * dist_to_cube, torch.zeros(n, device=self.device))
        close = not_attached & (dist_to_cube < r["close_approach_range_m"])
        reward += torch.where(close, r["close_approach_weight"] * dist_to_cube, torch.zeros(n, device=self.device))

        attached = self._is_attached
        reward += torch.where(attached & just_lifted, r["lift_bonus"] + r["stage_transition_bonus"], torch.zeros(n, device=self.device))
        after_lift = attached & self._has_lifted
        pre_lift = attached & (~self._has_lifted)
        reward += torch.where(after_lift, r["carry_distance_weight_after_lift"] * carry_dist, torch.zeros(n, device=self.device))
        reward += torch.where(pre_lift, r["carry_distance_weight"] * carry_dist, torch.zeros(n, device=self.device))

        carry_no_progress = attached & (carry_dist >= self._prev_carry_dist - r["carry_progress_tolerance_m"])
        idle_pen = torch.where(after_lift, r["attached_idle_penalty_after_lift"], r["attached_idle_penalty"])
        reward += torch.where(carry_no_progress, idle_pen, torch.zeros(n, device=self.device))

        lift_no_progress = pre_lift & (height_above_table <= self._prev_height + r["lift_progress_tolerance_m"])
        reward += torch.where(lift_no_progress, r["lift_progress_penalty"], torch.zeros(n, device=self.device))

        reward += torch.where(just_attached, r["attach_bonus"], torch.zeros(n, device=self.device))
        reward += torch.where(just_placed, r["place_bonus"], torch.zeros(n, device=self.device))
        reward += torch.where(just_released_early, r["premature_release_penalty"], torch.zeros(n, device=self.device))
        reward += torch.where(is_arm_collision, r["collision_penalty"], torch.zeros(n, device=self.device))
        reward += torch.where(is_stalled, r["stall_penalty"], torch.zeros(n, device=self.device))
        reward += torch.where(is_idle, r["idle_penalty"], torch.zeros(n, device=self.device))
        reward += r["cube_disturbance_weight"] * cube_disturbance

        wasted_motion = torch.linalg.norm(self._actions - self._prev_action, dim=-1)
        reward += r["wasted_motion_weight"] * wasted_motion

        knockout = cube_pos[:, 2] < self._table_top_z - self.task_cfg["failure"]["table_edge_margin_m"]
        reward += torch.where(knockout, r["knockout_penalty"], torch.zeros(n, device=self.device))

        self._prev_action = self._actions.clone()
        self._prev_carry_dist = carry_dist
        self._prev_height = height_above_table
        return reward

    def _get_observations(self) -> dict:
        n_arm = len(self._arm_joint_ids)
        obs = torch.cat(
            [
                self.robot.data.joint_pos[:, self._arm_joint_ids],
                self.robot.data.joint_vel[:, self._arm_joint_ids],
                self._ee_pos_local(),
                self._cube_pos(),
                self._dst_xy.expand(self.num_envs, 2),
                self._is_attached.float().unsqueeze(-1),
                self._suction_cmd_on.float().unsqueeze(-1),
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
        joint_pos[:, self._gripper_joint_ids] = self._gripper_fixed_pos
        joint_vel = torch.zeros_like(joint_pos)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self._is_attached[env_ids] = False
        self._has_attached[env_ids] = False
        self._has_lifted[env_ids] = False
        self._has_placed[env_ids] = False
        self._settle_count[env_ids] = 0
        self._stall_counter[env_ids] = 0
        self._idle_counter[env_ids] = 0
        self._steps_since_attach[env_ids] = 0
        self._prev_carry_dist[env_ids] = 0.0
        self._prev_height[env_ids] = 0.0
        self._prev_action[env_ids] = 0.0
        self._suction_cmd_on[env_ids] = False

        # Three-way curriculum draw (start_carrying / start_attached / from-scratch), same
        # cumulative-probability structure as SuctionPickPlaceEnv.reset. Curriculum poses/spawn
        # positions applied via write_root_pose_to_sim for the cube and write_joint_state_to_sim
        # for the arm, mirroring the MuJoCo env's direct qpos writes.
        curr = self.task_cfg["curriculum"]
        if curr.get("enabled", False):
            u = torch.rand(n, device=self.device)
            start_carrying_prob = curr.get("start_carrying_prob", 0.0)
            start_attached_prob = self._start_attached_prob
            start_carrying = u < start_carrying_prob
            start_attached = (~start_carrying) & (u < start_carrying_prob + start_attached_prob)
        else:
            start_carrying = torch.zeros(n, dtype=torch.bool, device=self.device)
            start_attached = torch.zeros(n, dtype=torch.bool, device=self.device)

        from_scratch = ~(start_carrying | start_attached)

        def pose_tensor(key: str) -> torch.Tensor:
            p = curr[key]
            return torch.tensor([p["shoulder_yaw"], p["shoulder_pitch"], p["shoulder_roll"], p["elbow"]], device=self.device)

        if start_carrying.any():
            ids = env_ids[start_carrying]
            pose = pose_tensor("near_dest_pose_rad").expand(len(ids), 4)
            jp = self.robot.data.joint_pos[ids].clone()
            jp[:, self._arm_joint_ids] = pose
            self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=ids)
            self._has_lifted[ids] = True

        if start_attached.any():
            ids = env_ids[start_attached]
            pose = pose_tensor("mid_carry_pose_rad").expand(len(ids), 4)
            jp = self.robot.data.joint_pos[ids].clone()
            jp[:, self._arm_joint_ids] = pose
            self.robot.write_joint_state_to_sim(jp, torch.zeros_like(jp), env_ids=ids)

        if (start_carrying | start_attached).any():
            attach_ids = env_ids[start_carrying | start_attached]
            self._attach_suction(attach_ids)
            self._has_attached[attach_ids] = True

        if from_scratch.any():
            ids = env_ids[from_scratch]
            xy_noise = (torch.rand(len(ids), 2, device=self.device) - 0.5) * 0.02
            pos = torch.zeros(len(ids), 3, device=self.device)
            pos[:, :2] = self._src_xy + xy_noise
            pos[:, 2] = self._floor_top_z + 0.02
            pos_w = pos + self.scene.env_origins[ids]
            quat = torch.zeros(len(ids), 4, device=self.device)
            quat[:, 0] = 1.0
            self.cube.write_root_pose_to_sim(torch.cat([pos_w, quat], dim=-1), env_ids=ids)
            self.cube.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=self.device), env_ids=ids)
