"""Adds a head-mounted TiledCamera to PickPlaceSceneCfg -- the Isaac Lab equivalent of
sim_env/rgbd_vision_wrapper.py wrapping SuctionPickPlaceEnv with mujoco.Renderer. TiledCamera
renders all envs' cameras into one batched GPU tensor per step (`data.output["rgb"/"distance_to_camera"]`),
replacing the MuJoCo wrapper's per-env `mujoco.Renderer.render()` call.
"""

from __future__ import annotations

import pathlib

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import isaaclab.sim as sim_utils

from ..pick_place.pick_place_env_cfg import PickPlaceSceneCfg

CONFIG_YAML = pathlib.Path(__file__).resolve().parents[2] / "config" / "pick_place_env.yaml"
CAMERA_CONFIG_YAML = pathlib.Path(__file__).resolve().parents[2] / "config" / "camera_rgbd_pick_place_env.yaml"


@configclass
class CameraPickPlaceSceneCfg(PickPlaceSceneCfg):
    head_camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Robot/torso_link/HeadCamera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.15), rot=(0.7071, 0.0, 0.7071, 0.0), convention="ros"),
        data_types=["rgb", "distance_to_camera"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 5.0)),
        width=128,
        height=128,
    )


@configclass
class CameraPickPlaceEnvCfg(DirectRLEnvCfg):
    decimation = 10
    episode_length_s = 30.0

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=10)
    scene: CameraPickPlaceSceneCfg = CameraPickPlaceSceneCfg(num_envs=512, env_spacing=2.5)

    action_space = 5
    # proprioceptive part only (rgb/depth are separate keys in the Dict observation, see
    # camera_pick_place_env.py::_get_observations) -- joint_pos(4)+joint_vel(4)+ee_pos(3)+
    # is_attached(1)+suction_cmd(1); cube_pos/dest_pos are withheld from the policy, same as
    # RGBDVisionWrapper's _PRIVILEGED_KEYS.
    observation_space = {"proprio": 13, "rgb": (3, 128, 128), "depth": (1, 128, 128)}
    state_space = 0

    config_path: str = str(CONFIG_YAML)
    camera_config_path: str = str(CAMERA_CONFIG_YAML)
