"""Load an SB3 checkpoint and roll out episodes for evaluation/video, mirroring
simulation/training/pick_place/train_ppo_pick_place.py's evaluate_checkpoint/render_checkpoint_video
helpers.

Usage:
    ./isaaclab.sh -p simulation/isaac_lab/scripts/play.py --task Isaac-PickPlace-Humanoid-v0 \
        --checkpoint runs/Isaac-PickPlace-Humanoid-v0/checkpoints/ckpt_2000000_steps.zip

Video recording:
    add --video (and, for a headless run, --headless --enable_cameras -- offscreen rendering
    needs a render product, which only exists with cameras enabled). --enable_cameras is an
    AppLauncher-registered flag; without it, env.render() has nothing to read frames from and
    RecordVideo will fail or produce empty video files. Small --num_envs (e.g. 1-4) makes for a
    much more legible video than the default 16 -- Isaac Lab's RecordVideo captures ONE render of
    the whole cloned-env grid, not a per-env video, so more envs just means more tiny robots
    crammed into the same frame.

        ./isaaclab.sh -p simulation/isaac_lab/scripts/play.py --task Isaac-TouchCube-Humanoid-v0 \
            --checkpoint runs/Isaac-TouchCube-Humanoid-v0/final_model.zip \
            --num_envs 4 --video --video_length 300 --headless --enable_cameras
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--num_episodes", type=int, default=10)
parser.add_argument("--video", action="store_true", default=False, help="Record a video of the rollout.")
parser.add_argument("--video_length", type=int, default=300, help="Video length, in control steps.")
AppLauncher.add_app_launcher_args(parser)
# parse_known_args, not parse_args: see view_scene.py's comment on the same call -- isaaclab_tasks
# does its own module-level argv parsing during import and a strict parse here crashes on our
# script's own custom args, which that inner parser never learned about.
args, _ = parser.parse_known_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

from isaaclab.envs import DirectRLEnvCfg  # noqa: E402
from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pathlib  # noqa: E402
import sys  # noqa: E402

# `simulation/isaac_lab` is our own package (not pip-installed) -- put `simulation/` (its parent)
# on sys.path so `import isaac_lab.tasks` below resolves it as a top-level package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import isaac_lab.tasks  # noqa: E402


def main() -> None:
    env_cfg: DirectRLEnvCfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    render_mode = "rgb_array" if args.video else None
    env = gym.make(args.task, cfg=env_cfg, render_mode=render_mode)

    if args.video:
        # Standard Isaac Lab idiom: RecordVideo wraps the raw gymnasium env (records ONE render of
        # the whole cloned-env grid per frame, not a per-env video -- see this file's module
        # docstring), so it must wrap BEFORE Sb3VecEnvWrapper turns the env into an SB3 VecEnv.
        # Sits next to the checkpoint file itself -- for final_model.zip (run root) that's
        # runs/<task>/videos/play; for a periodic checkpoints/ckpt_*.zip it's one level deeper
        # (runs/<task>/checkpoints/videos/play), which is fine, just not the run root. Verified:
        # an earlier .parent.parent version put videos a level too high for the final_model.zip
        # case (landed in runs/videos/play instead of runs/<task>/videos/play).
        video_folder = pathlib.Path(args.checkpoint).resolve().parent / "videos" / "play"
        video_folder.mkdir(parents=True, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(video_folder),
            step_trigger=lambda step: step == 0,
            video_length=args.video_length,
            disable_logger=True,
        )
        print(f"Recording video to {video_folder}")

    env = Sb3VecEnvWrapper(env)

    model = PPO.load(args.checkpoint, env=env)

    obs = env.reset()
    episode_returns = np.zeros(env.num_envs)
    finished_returns: list[float] = []
    successes = 0
    completed = 0

    while completed < args.num_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = env.step(action)
        episode_returns += reward
        for i, d in enumerate(done):
            if d:
                finished_returns.append(episode_returns[i])
                episode_returns[i] = 0.0
                completed += 1
                if infos[i].get("success", False):
                    successes += 1

    print(f"episodes={completed} mean_return={np.mean(finished_returns):.2f} "
          f"success_rate={successes / max(completed, 1):.2%}")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
