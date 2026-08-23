"""One-shot static-frame preview: builds a pipeline's env via its live_preview_env_factory, resets
it once, and renders a single external-camera frame -- reused by both the Simulation tab (preview an
environment preset before Activating it) and the Robot tab (preview a robot/scene file) so the
render setup (same mujoco.Renderer/camera as test_run.py) isn't duplicated a third time. Runs off
the GUI thread since constructing a MuJoCo env can take a couple of seconds.
"""

from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from pipelines import PipelineAdapter
from render_utils import external_camera, to_qimage

_VIEW_W, _VIEW_H = 480, 360


class PreviewRenderWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    error = pyqtSignal(str)

    def __init__(self, pipeline: PipelineAdapter, parent=None, temp_scene_content: str | None = None):
        super().__init__(parent)
        self._pipeline = pipeline
        # When set, temporarily overwrites pipeline.scene_config_path with this text for the
        # duration of the render (then restores the original) -- lets the Simulation tab preview a
        # *selected* environment preset that isn't the currently-Activated one, without needing to
        # thread a scene path through the env construction code.
        self._temp_scene_content = temp_scene_content

    def run(self) -> None:
        if self._pipeline.live_preview_env_factory is None:
            self.error.emit("This pipeline has no local env factory to preview (Isaac Lab pipelines render via their own viewer).")
            return
        scene_path = self._pipeline.scene_config_path
        original_content = None
        if self._temp_scene_content is not None and scene_path is not None and scene_path.is_file():
            original_content = scene_path.read_text(encoding="utf-8")
            scene_path.write_text(self._temp_scene_content, encoding="utf-8")
        env = None
        try:
            import mujoco
            env = self._pipeline.live_preview_env_factory()
            env.reset()
            renderer = mujoco.Renderer(env.unwrapped.model, height=_VIEW_H, width=_VIEW_W)
            renderer.update_scene(env.unwrapped.data, camera=external_camera())
            frame = renderer.render()
            self.frame_ready.emit(to_qimage(frame))
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if env is not None:
                env.close()
            if original_content is not None:
                scene_path.write_text(original_content, encoding="utf-8")
