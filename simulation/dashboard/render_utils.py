"""Shared MuJoCo-frame-to-QImage helpers used by test_run.py (a real single-robot rollout the
dashboard drives itself). Split out of live_preview.py when that module stopped spawning its own
envs and became a poller of the live frames the training process now writes -- see
simulation/training/RUN_CONVENTION.md.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtGui import QImage


def external_camera():
    import mujoco
    from training.camera_pick_place.rgbd_automation import (
        EXT_CAM_AZIMUTH,
        EXT_CAM_DISTANCE,
        EXT_CAM_ELEVATION,
        EXT_CAM_LOOKAT,
    )
    cam = mujoco.MjvCamera()
    cam.lookat = EXT_CAM_LOOKAT
    cam.distance = EXT_CAM_DISTANCE
    cam.azimuth = EXT_CAM_AZIMUTH
    cam.elevation = EXT_CAM_ELEVATION
    return cam


def to_qimage(frame: np.ndarray) -> QImage:
    frame = np.ascontiguousarray(frame)
    h, w, _ = frame.shape
    image = QImage(frame.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return image.copy()  # detach from the numpy buffer before it's reused/freed
