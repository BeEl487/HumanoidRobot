"""Suction pick-place task: port of sim_env/suction_pick_place_env.py."""

import gymnasium as gym

from . import pick_place_env, pick_place_env_cfg

gym.register(
    id="Isaac-PickPlace-Humanoid-v0",
    entry_point=f"{pick_place_env.__name__}:PickPlaceEnv",
    kwargs={"env_cfg_entry_point": f"{pick_place_env_cfg.__name__}:PickPlaceEnvCfg"},
    disable_env_checker=True,
)
