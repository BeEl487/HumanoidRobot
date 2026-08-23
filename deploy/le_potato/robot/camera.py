"""Camera interface -- reserved slot, no hardware decided yet.

docs/ARCHITECTURE.md §7 leaves camera count/type/mounting as an open
question. This defines the interface the rest of the control script and the
telemetry protocol expect, so wiring up a real camera later (USB webcam,
CSI module, RealSense, etc.) only means adding one class here.
"""

from __future__ import annotations

import base64


class CameraSource:
    """Base interface. Subclass this once camera hardware is chosen."""

    available: bool = False

    def get_latest_jpeg(self) -> bytes | None:
        """Return the most recent frame as JPEG bytes, or None if unavailable."""
        return None

    def get_latest_jpeg_b64(self) -> str | None:
        frame = self.get_latest_jpeg()
        return base64.b64encode(frame).decode("ascii") if frame is not None else None

    def close(self) -> None:
        pass


class NullCamera(CameraSource):
    """No camera hardware attached. Default until §7 is decided."""

    available = False
