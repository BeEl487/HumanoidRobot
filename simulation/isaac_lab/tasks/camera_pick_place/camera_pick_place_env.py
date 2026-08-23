"""Subclasses PickPlaceEnv to swap the observation for RGB-D + privileged-free proprioception, and
adds the camera-occlusion reward term -- port of sim_env/rgbd_vision_wrapper.py +
SuctionPickPlaceEnv's enable_camera_occlusion_penalty path. Physics/reward/curriculum logic is
otherwise identical to PickPlaceEnv, reused via inheritance rather than duplicated.
"""

from __future__ import annotations

import torch
import yaml

from ..pick_place.pick_place_env import PickPlaceEnv
from .camera_pick_place_env_cfg import CameraPickPlaceEnvCfg


class CameraPickPlaceEnv(PickPlaceEnv):
    cfg: CameraPickPlaceEnvCfg

    def __init__(self, cfg: CameraPickPlaceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        with open(cfg.camera_config_path, encoding="utf-8") as f:
            self.camera_cfg = yaml.safe_load(f)
        self._camera = self.scene["head_camera"]

    def _get_camera_occlusion_penalty(self) -> torch.Tensor:
        """Port of SuctionPickPlaceEnv._camera_occlusion_penalty, vectorized. Penalizes the EE for
        sitting in the camera's direct line of sight to the cube during a pre-attach approach --
        projects ee_pos onto the camera->cube segment and checks perpendicular distance."""
        r = self._r
        cam_pos = self._camera.data.pos_w
        cube_pos = self._cube_pos() + self.scene.env_origins
        ee_pos = self._ee_pos()

        to_cube = cube_pos - cam_pos
        dist_to_cube = torch.linalg.norm(to_cube, dim=-1).clamp(min=1e-6)
        to_ee = ee_pos - cam_pos
        t = (to_ee * to_cube).sum(dim=-1) / (dist_to_cube * dist_to_cube)
        in_band = (t > 0.05) & (t < 0.85)
        perp = torch.linalg.norm(to_ee - t.unsqueeze(-1) * to_cube, dim=-1)
        radius = r["camera_occlusion_radius_m"]
        blocking = in_band & (perp < radius) & (~self._is_attached)
        return torch.where(blocking, r["camera_occlusion_penalty"], torch.zeros_like(perp))

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        return reward + self._get_camera_occlusion_penalty()

    def _get_observations(self) -> dict:
        proprio = torch.cat(
            [
                self.robot.data.joint_pos[:, self._arm_joint_ids],
                self.robot.data.joint_vel[:, self._arm_joint_ids],
                self._ee_pos_local(),
                self._is_attached.float().unsqueeze(-1),
                self._suction_cmd_on.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        rgb = self._camera.data.output["rgb"][..., :3].permute(0, 3, 1, 2).float()  # (N,3,H,W)
        depth = self._camera.data.output["distance_to_camera"]
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)
        else:
            depth = depth.permute(0, 3, 1, 2)
        return {"proprio": proprio, "rgb": rgb, "depth": depth}
