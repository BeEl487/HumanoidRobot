"""Boot Isaac Sim with the GUI and step one of the tasks live so the scene is visible and the
viewport camera can be freely moved by hand -- fixes what a recorded --video clip can't: a bad
fixed camera angle, and answers "is it actually doing something" in real time rather than from a
clip. Without --checkpoint, steps with zero actions (pure scene inspection, no policy needed).
With --checkpoint, loads an SB3 PPO checkpoint and drives the robot with its actual (deterministic)
actions -- the live equivalent of play.py's rollout, minus video recording.

Usage:
    ./isaaclab.sh -p simulation/isaac_lab/scripts/view_scene.py --task Isaac-PickPlace-Humanoid-v0 --num_envs 4
    ./isaaclab.sh -p simulation/isaac_lab/scripts/view_scene.py --task Isaac-TouchCube-Humanoid-v0 \
        --checkpoint runs/Isaac-TouchCube-Humanoid-v0/final_model.zip --num_envs 4
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-PickPlace-Humanoid-v0")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--checkpoint", type=str, default=None, help="SB3 PPO checkpoint to drive the robot with. Omit for zero-action scene inspection.")
AppLauncher.add_app_launcher_args(parser)
# parse_known_args, not parse_args: isaaclab_tasks does its own module-level argv parsing
# (Hydra-config related) during `import isaaclab_tasks` -- a strict parse_args() here leaves no
# trace of that, but isaaclab_tasks's own inner parser then chokes on our script's own --task/
# --num_envs args, which it never learned about, crashing the whole app during extension startup.
# Matches the pattern Isaac Lab's own example scripts use for exactly this reason.
args, _ = parser.parse_known_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402

from isaaclab.envs import DirectRLEnvCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import pathlib  # noqa: E402
import sys  # noqa: E402

# `simulation/isaac_lab` is our own package (not pip-installed) -- put `simulation/` (its parent)
# on sys.path so `import isaac_lab.tasks` below resolves it as a top-level package.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import isaac_lab.tasks  # noqa: E402


def main() -> None:
    env_cfg: DirectRLEnvCfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    # Starting point only -- this is an interactive GUI window, so drag/scroll/orbit in the
    # viewport to actually find a good angle instead of relying on this fixed guess. Roughly
    # centered on env_0's robot/table area (small: torso ~0.3m, arm links ~2cm radius, easy to
    # frame wrong -- see the mount-height/visual-geometry issues this exact scene had earlier).
    env.unwrapped.sim.set_camera_view(eye=(1.4, -1.2, 1.5), target=(0.1, -0.05, 0.85))

    if args.checkpoint:
        from isaaclab_rl.sb3 import Sb3VecEnvWrapper  # noqa: E402
        from stable_baselines3 import PPO  # noqa: E402

        vec_env = Sb3VecEnvWrapper(env)
        model = PPO.load(args.checkpoint, env=vec_env)
        obs = vec_env.reset()
        print(f"Driving with checkpoint: {args.checkpoint}")
        while simulation_app.is_running():
            action, _ = model.predict(obs, deterministic=True)
            obs, _reward, _done, _infos = vec_env.step(action)
        vec_env.close()
    else:
        zero_action = torch.zeros(env.unwrapped.num_envs, env_cfg.action_space, device=env.unwrapped.device)
        while simulation_app.is_running():
            env.step(zero_action)
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
