"""RGB-D pick-place task: port of train_rgbd_pick_place.py's RGBDVisionWrapper-wrapped env."""

import gymnasium as gym

from . import camera_pick_place_env, camera_pick_place_env_cfg

gym.register(
    id="Isaac-CameraPickPlace-Humanoid-v0",
    entry_point=f"{camera_pick_place_env.__name__}:CameraPickPlaceEnv",
    kwargs={"env_cfg_entry_point": f"{camera_pick_place_env_cfg.__name__}:CameraPickPlaceEnvCfg"},
    disable_env_checker=True,
)
