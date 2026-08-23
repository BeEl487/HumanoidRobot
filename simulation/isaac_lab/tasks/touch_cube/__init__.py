"""Minimal touch-the-cube task -- see touch_cube_env_cfg.py for why this task exists."""

import gymnasium as gym

from . import touch_cube_env, touch_cube_env_cfg

gym.register(
    id="Isaac-TouchCube-Humanoid-v0",
    entry_point=f"{touch_cube_env.__name__}:TouchCubeEnv",
    kwargs={"env_cfg_entry_point": f"{touch_cube_env_cfg.__name__}:TouchCubeEnvCfg"},
    disable_env_checker=True,
)
