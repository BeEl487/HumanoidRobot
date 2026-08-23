"""Test Run tab support: roll out one chosen checkpoint on a single robot, showing an external
third-person view side by side with the robot's own head-camera POV (exactly the RGB channel the
policy receives -- reused directly from RGBDVisionWrapper's observation rather than re-rendered),
plus live per-step stats. Same rollout logic as scripts/watch_policy.py and render_policy_rollout.py,
rendering to QImages for embedding here instead of opening mujoco.viewer's own window.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from pipelines import PipelineAdapter
from render_utils import external_camera, to_qimage
from sim_env.domain_randomization import randomize_lighting

_VIEW_W, _VIEW_H = 480, 360


class TestRunWorker(QThread):
    frames_ready = pyqtSignal(QImage, QImage)  # (external view, head-camera POV)
    stats_ready = pyqtSignal(dict)
    status_changed = pyqtSignal(str)

    def __init__(self, pipeline: PipelineAdapter, checkpoint_path: Path, parent=None):
        super().__init__(parent)
        self._pipeline = pipeline
        self._checkpoint_path = checkpoint_path
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        import mujoco
        from stable_baselines3 import PPO

        self.status_changed.emit(f"Loading {self._checkpoint_path.name}…")
        model = PPO.load(str(self._checkpoint_path), device="cpu")
        env = self._pipeline.live_preview_env_factory()
        renderer = mujoco.Renderer(env.unwrapped.model, height=_VIEW_H, width=_VIEW_W)
        camera = external_camera()
        # Captured once, before any randomization -- randomize_lighting jitters around this fixed
        # baseline rather than the light's current position so many episode resets in one long
        # test-rollout session can't compound into unbounded drift.
        light_nominal_pos = env.unwrapped.model.light_pos[0].copy()

        def reset_env(seed: int):
            obs, info = env.reset(seed=seed)
            # Object pose/friction/mass are already re-randomized on every
            # SuctionPickPlaceEnv.reset() call regardless of seed; this adds lighting on top so a
            # watched test rollout isn't visually identical run to run.
            randomize_lighting(env.unwrapped.model, env.unwrapped._rng, light_nominal_pos)
            return obs, info

        episode = 0
        try:
            obs, info = reset_env(episode)
            episode_reward, step = 0.0, 0
            self.status_changed.emit(f"Running {self._checkpoint_path.name}")
            while not self._stop_requested:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                step += 1

                renderer.update_scene(env.unwrapped.data, camera=camera)
                ext_frame = renderer.render()
                pov_frame = np.moveaxis(obs["rgb"], 0, -1) if "rgb" in obs else ext_frame
                self.frames_ready.emit(to_qimage(ext_frame), to_qimage(pov_frame))

                self.stats_ready.emit({
                    "episode": episode,
                    "step": step,
                    "reward": reward,
                    "episode_reward": episode_reward,
                    "stage": info.get("stage"),
                    "attached": info.get("attached"),
                    "success": info.get("success"),
                    "ee_to_cube_dist": info.get("ee_to_cube_dist"),
                })

                if terminated or truncated:
                    episode += 1
                    obs, info = reset_env(episode)
                    episode_reward, step = 0.0, 0

                time.sleep(1.0 / env.unwrapped.control_hz)
        finally:
            env.close()
