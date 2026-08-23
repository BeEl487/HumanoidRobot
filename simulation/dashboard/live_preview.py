"""Live Training View support: a lightweight poller of the live_status.json + live/<camera>.jpg
files the training process itself writes (simulation/training/RUN_CONVENTION.md #3/#4).

This used to spawn its own duplicate envs and periodically reload the latest checkpoint from disk
to "watch" training. That approach is gone: the training process now writes these files directly
from the literal in-memory policy it's optimizing, once a second, so the dashboard's job here is
just to poll two small files -- cheap enough that a QTimer is all this needs, no worker thread. This
also makes it engine-agnostic for free: it works the same way for MuJoCo and Isaac Lab runs, since
both write the same file shapes.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtGui import QImage

from discovery import live_frame_path, read_live_status

POLL_INTERVAL_MS = 150  # matches the training side's ~0.15s live-frame write cadence (see LIVE_TICK_SECONDS)


class LiveStatusPoller(QObject):
    status_changed = pyqtSignal(object)  # discovery.LiveStatus | None
    frame_ready = pyqtSignal(str, QImage)  # (camera_name, image)

    def __init__(self, run_dir: Path, parent=None):
        super().__init__(parent)
        self._run_dir = run_dir
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self._last_frame_mtime: dict[str, float] = {}

    def start(self) -> None:
        self._poll()
        self._timer.start(POLL_INTERVAL_MS)

    def stop(self) -> None:
        self._timer.stop()

    def _poll(self) -> None:
        status = read_live_status(self._run_dir)
        self.status_changed.emit(status)
        if status is None or not status.is_fresh:
            return
        for camera in status.cameras:
            path = live_frame_path(self._run_dir, camera)
            if path is None:
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if self._last_frame_mtime.get(camera) == mtime:
                continue  # unchanged since the last poll -- don't re-decode/re-emit
            self._last_frame_mtime[camera] = mtime
            image = QImage(str(path))
            if not image.isNull():
                self.frame_ready.emit(camera, image)
