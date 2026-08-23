"""SB3 callback for Isaac Lab training: writes `live_status.json` + `live/<camera>.jpg` per
`simulation/training/RUN_CONVENTION.md`, mirroring the mujoco pipeline's `RGBDArtifactCallback`
(`simulation/training/camera_pick_place/rgbd_automation.py`) -- but reading the camera tensor Isaac
Lab's TiledCamera sensor already computes every step for image-observation tasks (zero extra render
cost), rather than stepping a second env the way the mujoco side does.

Isaac Lab's batched envs already reset individual envs constantly on their own (many short parallel
episodes), so unlike the mujoco side this doesn't need to force an artificial reset to satisfy
RUN_CONVENTION.md's "reset at least every 10s" requirement -- that's true here structurally.

NOT VERIFIED LOCALLY: no Isaac Sim is installed on the machine this was written on (see
simulation/dashboard/pipelines.py's isaaclab.sh detection -- it returns unavailable here). The
`_grab_camera_frame` attribute-unwrap chain is a best-effort guess at Sb3VecEnvWrapper's wrapped-env
attribute name; it's defensive (never raises into the training loop) but should be smoke-tested on a
machine that actually has Isaac Sim before being trusted.
"""

from __future__ import annotations

import pathlib
import sys
import time
from datetime import datetime, timezone

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from training.live_status import clear_live_status, write_live_frame, write_live_status  # noqa: E402

TICK_SECONDS = 1.0

# Only Isaac-CameraPickPlace-Humanoid-v0 has a camera today (camera_pick_place_env.py's
# TiledCameraCfg "head_camera", see camera_pick_place_env.py:23,59). The other three tasks are
# state-only -- they still get live_status.json (so "is something training, at what step" works
# everywhere) but no camera frame; the dashboard falls back to its "Launch Isaac Sim Viewer" button
# for actually watching those.
CAMERA_SENSOR_NAMES: dict[str, str] = {
    "Isaac-CameraPickPlace-Humanoid-v0": "head_camera",
}


class LiveStatusCallback(BaseCallback):
    def __init__(self, run_dir: pathlib.Path, task: str, verbose: int = 0):
        super().__init__(verbose)
        self.run_dir = run_dir
        self.camera_name = CAMERA_SENSOR_NAMES.get(task)
        self._last_tick = 0.0
        self._episode_started = datetime.now(timezone.utc)

    def _on_step(self) -> bool:
        now = time.time()
        if now - self._last_tick < TICK_SECONDS:
            return True
        self._last_tick = now

        cameras: list[str] = []
        if self.camera_name is not None:
            frame = self._grab_camera_frame()
            if frame is not None:
                write_live_frame(self.run_dir, self.camera_name, frame)
                cameras = [self.camera_name]

        write_live_status(
            self.run_dir, sim_engine="isaac_lab", step=self.num_timesteps,
            cameras=cameras, episode_started=self._episode_started,
        )
        return True

    def _unwrap_direct_env(self):
        """Isaac Lab's Sb3VecEnvWrapper wraps the single batched DirectRLEnv -- try the common
        gymnasium/Isaac Lab attribute names to reach it and its `.scene`."""
        candidate = self.training_env
        for _ in range(5):
            if hasattr(candidate, "scene"):
                return candidate
            next_candidate = None
            for attr in ("unwrapped", "venv", "env"):
                next_candidate = getattr(candidate, attr, None)
                if next_candidate is not None and next_candidate is not candidate:
                    break
            if next_candidate is None or next_candidate is candidate:
                return None
            candidate = next_candidate
        return candidate if hasattr(candidate, "scene") else None

    def _grab_camera_frame(self) -> np.ndarray | None:
        try:
            direct_env = self._unwrap_direct_env()
            if direct_env is None:
                return None
            camera = direct_env.scene[self.camera_name]
            rgb = camera.data.output["rgb"][0, ..., :3]  # first env in the batch, (H, W, 3)
            return rgb.detach().cpu().numpy().astype(np.uint8)
        except Exception:
            # Best-effort telemetry -- must never take down training.
            return None

    def _on_training_end(self) -> None:
        clear_live_status(self.run_dir)
