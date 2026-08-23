"""Dual-arm bin-picking/sorting task: port of sim_env/bin_picking_env.py."""

import gymnasium as gym

from . import bin_sorter_env, bin_sorter_env_cfg

gym.register(
    id="Isaac-BinSorter-Humanoid-v0",
    entry_point=f"{bin_sorter_env.__name__}:BinSorterEnv",
    kwargs={"env_cfg_entry_point": f"{bin_sorter_env_cfg.__name__}:BinSorterEnvCfg"},
    disable_env_checker=True,
)
