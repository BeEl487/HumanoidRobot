"""SB3 PPO training entrypoint for the Isaac Lab tasks -- port of
simulation/training/pick_place/train_ppo_pick_place.py onto Isaac Lab's batched envs. Kept on SB3
(via isaaclab_rl.sb3.Sb3VecEnvWrapper) rather than rsl_rl/rl_games/skrl specifically so the
hyperparameters in isaac_lab/config/*.yaml (ported from config/train_pick_place_ppo.yaml /
config/camera_rgbd_pick_place_train.yaml, including their entropy-collapse/runaway history) carry
over directly instead of being re-derived for a different RL library's conventions.

Usage (from an Isaac Lab install):
    ./isaaclab.sh -p simulation/isaac_lab/scripts/train.py --task Isaac-PickPlace-Humanoid-v0 --num_envs 4096
"""

from __future__ import annotations

import argparse
import pathlib

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--ppo_config", type=str, default=None, help="Override the task's default PPO config YAML")
parser.add_argument("--resume_checkpoint", type=str, default=None)
AppLauncher.add_app_launcher_args(parser)
# parse_known_args, not parse_args: see view_scene.py's comment on the same call -- isaaclab_tasks
# does its own module-level argv parsing during import and a strict parse here crashes on our
# script's own custom args, which that inner parser never learned about.
args, _ = parser.parse_known_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Imports below require the simulation app to already be running -- Isaac Lab convention.
import gymnasium as gym  # noqa: E402
import yaml  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import CheckpointCallback  # noqa: E402

from isaaclab.envs import DirectRLEnvCfg  # noqa: E402
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import sys  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# `simulation/isaac_lab` is our own package (not pip-installed) -- put `simulation/` (its parent)
# on sys.path so `import isaac_lab.tasks` below resolves it as a top-level package.
sys.path.insert(0, str(REPO_ROOT.parent))
import isaac_lab.tasks  # noqa: E402  (gym.register side effects)
from live_status_callback import LiveStatusCallback  # noqa: E402

_DEFAULT_PPO_CONFIG = {
    "Isaac-PickPlace-Humanoid-v0": REPO_ROOT / "config" / "pick_place_env.yaml",
    "Isaac-CameraPickPlace-Humanoid-v0": REPO_ROOT / "config" / "camera_rgbd_pick_place_env.yaml",
    "Isaac-BinSorter-Humanoid-v0": REPO_ROOT / "config" / "bin_sorter_env.yaml",
    "Isaac-TouchCube-Humanoid-v0": REPO_ROOT / "config" / "touch_cube_env.yaml",
}


def main() -> None:
    env_cfg: DirectRLEnvCfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    env = Sb3VecEnvWrapper(env)

    ppo_config_path = pathlib.Path(args.ppo_config) if args.ppo_config else _DEFAULT_PPO_CONFIG[args.task]
    with open(ppo_config_path, encoding="utf-8") as f:
        ppo_cfg = yaml.safe_load(f)

    run_dir = REPO_ROOT / "runs" / args.task
    run_dir.mkdir(parents=True, exist_ok=True)

    policy_kwargs = ppo_cfg.get("policy_kwargs", {})
    model_kwargs = dict(
        learning_rate=ppo_cfg.get("learning_rate", 3e-4),
        n_steps=ppo_cfg.get("n_steps", 128),
        batch_size=ppo_cfg.get("batch_size", 64),
        ent_coef=ppo_cfg.get("ent_coef", 0.0),
        policy_kwargs=policy_kwargs or None,
        tensorboard_log=str(run_dir),
        verbose=1,
        device=ppo_cfg.get("device", "auto"),
    )

    if args.resume_checkpoint:
        model = PPO.load(args.resume_checkpoint, env=env, **model_kwargs)
    else:
        policy = "MultiInputPolicy" if isinstance(env.observation_space, gym.spaces.Dict) else "MlpPolicy"
        model = PPO(policy, env, **model_kwargs)

    checkpoint_cb = CheckpointCallback(
        save_freq=max(ppo_cfg.get("eval_freq", 200_000) // max(args.num_envs or 1, 1), 1),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="ckpt",
    )
    # Live Training View support (RUN_CONVENTION.md #3/#4) -- see live_status_callback.py.
    live_status_cb = LiveStatusCallback(run_dir, args.task)

    model.learn(
        total_timesteps=ppo_cfg.get("total_timesteps", 2_000_000),
        callback=[checkpoint_cb, live_status_cb],
    )
    model.save(str(run_dir / "final_model"))

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
