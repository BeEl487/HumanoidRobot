"""Interactive MuJoCo scene viewer: mouse orbit/pan/zoom, joint-pose sliders, camera switching, and
click-to-place sensor markers. Shared by the Robot tab (inspect/pose the active model) and the
Environment tab (formerly "Simulation" -- see environment_panel.py) so both get the same widget
instead of two divergent implementations.

Renders via the same offscreen mujoco.Renderer already used by preview_render.py/test_run.py rather
than a live OpenGL widget -- every interaction (drag, slider move, wheel) just triggers another
render call, which is fast enough at this scene's size (a few tens of ms) to feel responsive without
the added complexity/fragility of embedding a real GL context inside PyQt6 on Windows.

Sensor placement is deliberately NOT written to the URDF/MJCF by this widget -- per robot_panel.py's
existing "structural model edits go through the tab's AI agent, not dashboard code" design, a click
in "Add sensor" mode only computes the 3D pick point (via MuJoCo's own segmentation + depth buffers,
see _unproject_pick) and hands a ready-made prompt to the agent chat docked under this tab
(agent_dock.py) to actually edit the file and rebuild the model. Once a real <site>/<sensor> exists,
it shows up here automatically on the next render (see _sensor_marker_geoms) -- no further wiring
needed.
"""

from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QPoint, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QMouseEvent, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from pipelines import PipelineAdapter
from render_utils import to_qimage

_VIEW_W, _VIEW_H = 560, 420
_SLIDER_STEPS_PER_RAD = 1000  # QSlider is integer-only; joint sliders work in millirad units
_MARKER_RGBA = (1.0, 0.15, 0.15, 1.0)
_MARKER_SIZE_M = 0.012
_SENSOR_TYPES = ["touch", "force", "torque", "accelerometer", "gyro", "rangefinder", "camera (site only)"]


class _EnvBuildWorker(QThread):
    ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, pipeline: PipelineAdapter, parent=None):
        super().__init__(parent)
        self._pipeline = pipeline

    def run(self) -> None:
        try:
            env = self._pipeline.live_preview_env_factory()
            env.reset()
            self.ready.emit(env)
        except Exception as exc:  # noqa: BLE001 -- surfaced to the UI, not swallowed
            self.error.emit(str(exc))


class InteractiveMujocoView(QWidget):
    sensor_pick_requested = pyqtSignal(str)  # ready-made prompt text for the tab's docked AI agent

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None
        self._env = None
        self._renderer = None
        self._build_worker: _EnvBuildWorker | None = None
        self._cam = None  # mujoco.MjvCamera, built lazily (import mujoco is somewhat slow)
        self._default_cam_kwargs: dict | None = None
        self._joint_ids: list[int] = []
        self._joint_sliders: dict[int, QSlider] = {}
        self._picking = False
        self._drag_last: QPoint | None = None
        self._drag_button: Qt.MouseButton | None = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        left = QVBoxLayout()
        self.image_label = QLabel("Select a pipeline to load its scene.")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #333; border-radius: 6px; background: #12171f;")
        self.image_label.setMinimumSize(_VIEW_W, _VIEW_H)
        self.image_label.setMouseTracking(True)
        self.image_label.installEventFilter(self)
        left.addWidget(self.image_label, stretch=1)

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Camera:"))
        self.camera_combo = QComboBox()
        self.camera_combo.addItem("Free (orbit)")
        self.camera_combo.currentIndexChanged.connect(self._render_frame)
        controls_row.addWidget(self.camera_combo)
        self.pick_button = QPushButton("Add sensor…")
        self.pick_button.setCheckable(True)
        self.pick_button.toggled.connect(self._on_pick_toggled)
        controls_row.addWidget(self.pick_button)
        self.reset_view_button = QPushButton("Reset view")
        self.reset_view_button.clicked.connect(self._reset_camera)
        controls_row.addWidget(self.reset_view_button)
        controls_row.addStretch()
        left.addLayout(controls_row)

        self.hint_label = QLabel("Drag to orbit  ·  wheel to zoom  ·  shift-drag to pan")
        self.hint_label.setObjectName("mutedLabel")
        left.addWidget(self.hint_label)
        outer.addLayout(left, stretch=2)

        joints_box = QGroupBox("Joint pose (kinematic pose only -- no physics stepping)")
        joints_outer = QVBoxLayout()
        joints_scroll = QScrollArea()
        joints_scroll.setWidgetResizable(True)
        joints_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        joints_container = QWidget()
        self.joints_form = QFormLayout(joints_container)
        joints_scroll.setWidget(joints_container)
        joints_outer.addWidget(joints_scroll)
        self.zero_pose_button = QPushButton("Zero pose")
        self.zero_pose_button.clicked.connect(self._zero_pose)
        joints_outer.addWidget(self.zero_pose_button)
        joints_box.setLayout(joints_outer)
        outer.addWidget(joints_box, stretch=1)

    # -- pipeline / env lifecycle ------------------------------------------------

    def set_pipeline(self, pipeline: PipelineAdapter) -> None:
        if self._pipeline is pipeline:
            return
        self._pipeline = pipeline
        self._close_env()
        if pipeline.live_preview_env_factory is None:
            self.image_label.setText("This pipeline has no local scene to preview (Isaac Lab renders via its own viewer).")
            self.image_label.setPixmap(QPixmap())
            return
        # Deferred to showEvent() rather than built here: this is called from set_context() on
        # every pipeline/run change regardless of which tab is currently visible (see app.py), so
        # building eagerly meant the Robot and Environment tabs' views could both be constructing
        # their own mujoco.Renderer (a GLFW-backed offscreen GL context on Windows) at the same
        # time -- observed as a "gladLoadGL" failure from a second context colliding with the
        # first. Only ever holding one live Renderer per process (the currently-visible tab's)
        # avoids that entirely.
        if self.isVisible():
            self._rebuild_env("Loading scene…")
        else:
            self.image_label.setText("Scene will load when this tab is opened.")

    def resample_domain_randomization(self) -> None:
        """Re-runs env.reset() on the already-built env -- domain randomization (object pose,
        lighting, friction/mass -- see sim_env/domain_randomization.py) is re-sampled on every
        reset, so this is the "Test domain randomization" action: same env, a fresh sample."""
        if self._env is None:
            return
        self._env.reset()
        self._render_frame()

    def _rebuild_env(self, loading_text: str) -> None:
        if self._pipeline is None or self._pipeline.live_preview_env_factory is None:
            return
        self.image_label.setText(loading_text)
        worker = _EnvBuildWorker(self._pipeline)
        worker.ready.connect(self._on_env_ready)
        worker.error.connect(self._on_env_error)
        worker.finished.connect(lambda: setattr(self, "_build_worker", None))
        self._build_worker = worker
        worker.start()

    def _on_env_error(self, message: str) -> None:
        self.image_label.setText(f"Failed to load scene: {message}")

    def _on_env_ready(self, env) -> None:
        import mujoco

        self._close_env()
        self._env = env
        model = env.unwrapped.model
        self._renderer = mujoco.Renderer(model, height=_VIEW_H, width=_VIEW_W)

        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        self.camera_combo.addItem("Free (orbit)")
        for i in range(model.ncam):
            self.camera_combo.addItem(model.camera(i).name or f"camera_{i}")
        self.camera_combo.blockSignals(False)

        self._reset_camera()
        self._build_joint_sliders(model)
        self._render_frame()

    def _close_env(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._env is not None:
            self._env.close()
            self._env = None
        self._joint_sliders.clear()
        for row in reversed(range(self.joints_form.rowCount())):
            self.joints_form.removeRow(row)

    def closeEvent(self, event) -> None:  # noqa: N802 -- Qt override
        self._close_env()
        super().closeEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802 -- Qt override
        super().showEvent(event)
        if self._env is None and self._pipeline is not None and self._pipeline.live_preview_env_factory is not None:
            self._rebuild_env("Loading scene…")

    def hideEvent(self, event) -> None:  # noqa: N802 -- Qt override
        # Release the GL context the moment this tab isn't visible, rather than keeping it alive
        # in the background -- see set_pipeline()'s comment on why only one can safely exist at once.
        self._close_env()
        super().hideEvent(event)

    # -- camera -------------------------------------------------------------

    def _reset_camera(self) -> None:
        import mujoco
        from training.camera_pick_place.rgbd_automation import (
            EXT_CAM_AZIMUTH,
            EXT_CAM_DISTANCE,
            EXT_CAM_ELEVATION,
            EXT_CAM_LOOKAT,
        )

        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self._env.unwrapped.model, cam)
        cam.lookat[:] = EXT_CAM_LOOKAT
        cam.distance = EXT_CAM_DISTANCE
        cam.azimuth = EXT_CAM_AZIMUTH
        cam.elevation = EXT_CAM_ELEVATION
        self._cam = cam
        self.camera_combo.setCurrentIndex(0)
        self._render_frame()

    def _active_camera(self):
        idx = self.camera_combo.currentIndex()
        if idx <= 0:
            return self._cam
        return self.camera_combo.currentText()  # named model camera -- mujoco accepts the name directly

    # -- joints ---------------------------------------------------------------

    def _build_joint_sliders(self, model) -> None:
        import mujoco

        self._joint_ids = []
        for j in range(model.njnt):
            if model.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                continue
            lo, hi = model.jnt_range[j]
            if lo >= hi:
                continue  # unlimited joint -- no sensible slider range
            self._joint_ids.append(j)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(int(lo * _SLIDER_STEPS_PER_RAD))
            slider.setMaximum(int(hi * _SLIDER_STEPS_PER_RAD))
            qpos_adr = model.jnt_qposadr[j]
            slider.setValue(int(self._env.unwrapped.data.qpos[qpos_adr] * _SLIDER_STEPS_PER_RAD))
            slider.valueChanged.connect(lambda value, joint=j: self._on_joint_slider(joint, value))
            self._joint_sliders[j] = slider
            self.joints_form.addRow(model.joint(j).name, slider)

    def _on_joint_slider(self, joint_id: int, value: int) -> None:
        import mujoco

        model = self._env.unwrapped.model
        data = self._env.unwrapped.data
        qpos_adr = model.jnt_qposadr[joint_id]
        data.qpos[qpos_adr] = value / _SLIDER_STEPS_PER_RAD
        mujoco.mj_forward(model, data)
        self._render_frame()

    def _zero_pose(self) -> None:
        for joint_id, slider in self._joint_sliders.items():
            slider.setValue(0)  # triggers _on_joint_slider -> re-render, per joint

    # -- rendering ------------------------------------------------------------

    def _sensor_marker_geoms(self, model):
        """One (pos, name) pair per <site> in the model -- the placement convention MuJoCo sensors
        use (a sensor references a site, not a raw body offset). Empty on the current model (no
        sites defined yet -- see this module's docstring); starts returning real markers the moment
        an agent-authored URDF/MJCF edit adds one, no further code change needed here."""
        return [(model.site_pos[s].copy(), model.site(s).name) for s in range(model.nsite)]

    def _render_frame(self) -> None:
        import mujoco

        if self._env is None or self._renderer is None:
            return
        camera = self._active_camera()
        self._renderer.update_scene(self._env.unwrapped.data, camera=camera)
        scene = self._renderer.scene
        model = self._env.unwrapped.model
        for pos, _name in self._sensor_marker_geoms(model):
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_SPHERE, [_MARKER_SIZE_M, 0, 0],
                pos, np.eye(3).flatten(), np.array(_MARKER_RGBA, dtype=np.float32),
            )
            scene.ngeom += 1
        frame = self._renderer.render()
        self.image_label.setPixmap(QPixmap.fromImage(to_qimage(frame)).scaled(
            self.image_label.width(), self.image_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))

    # -- mouse: orbit / pan / zoom / pick --------------------------------------

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is not self.image_label or self._env is None:
            return False
        if event.type() == QEvent.Type.MouseButtonPress:
            return self._handle_press(event)
        if event.type() == QEvent.Type.MouseMove:
            return self._handle_move(event)
        if event.type() == QEvent.Type.MouseButtonRelease:
            return self._handle_release(event)
        if event.type() == QEvent.Type.Wheel:
            return self._handle_wheel(event)
        return False

    def _handle_press(self, event: QMouseEvent) -> bool:
        if self._picking and event.button() == Qt.MouseButton.LeftButton:
            self._do_pick(event.position().toPoint())
            return True
        if self.camera_combo.currentIndex() != 0:
            return False  # orbit/pan only make sense on the free camera
        self._drag_last = event.position().toPoint()
        self._drag_button = event.button()
        return True

    def _handle_move(self, event: QMouseEvent) -> bool:
        if self._drag_last is None or self._cam is None:
            return False
        pos = event.position().toPoint()
        dx, dy = pos.x() - self._drag_last.x(), pos.y() - self._drag_last.y()
        self._drag_last = pos
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if shift or self._drag_button == Qt.MouseButton.RightButton:
            # Pan: move lookat along the view's screen-space right/up directions, scaled by
            # distance so panning still feels proportional whether zoomed in or out.
            scale = self._cam.distance * 0.002
            azim = math.radians(self._cam.azimuth)
            right = np.array([-math.sin(azim), math.cos(azim), 0.0])
            up = np.array([0.0, 0.0, 1.0])
            self._cam.lookat[:] = np.array(self._cam.lookat) - right * dx * scale + up * dy * scale
        else:
            self._cam.azimuth = (self._cam.azimuth - dx * 0.4) % 360
            self._cam.elevation = max(-89.0, min(89.0, self._cam.elevation - dy * 0.4))
        self._render_frame()
        return True

    def _handle_release(self, event: QMouseEvent) -> bool:
        self._drag_last = None
        self._drag_button = None
        return True

    def _handle_wheel(self, event: QWheelEvent) -> bool:
        if self._cam is None or self.camera_combo.currentIndex() != 0:
            return False
        factor = 0.9 if event.angleDelta().y() > 0 else 1.1
        self._cam.distance = max(0.05, self._cam.distance * factor)
        self._render_frame()
        return True

    # -- sensor picking ---------------------------------------------------------

    def _on_pick_toggled(self, checked: bool) -> None:
        self._picking = checked
        self.hint_label.setText(
            "Click a point on the robot to place a sensor there" if checked
            else "Drag to orbit  ·  wheel to zoom  ·  shift-drag to pan"
        )

    def _do_pick(self, pixel: QPoint) -> None:
        result = self._unproject_pick(pixel)
        if result is None:
            QMessageBox.information(self, "Add sensor", "No surface under that point -- click on the robot.")
            return
        world_pos, body_name = result

        name, ok = QInputDialog.getText(self, "Add sensor", "Sensor name:")
        name = name.strip()
        if not ok or not name:
            return
        sensor_type, ok = QInputDialog.getItem(self, "Add sensor", "Sensor type:", _SENSOR_TYPES, 0, False)
        if not ok:
            return

        prompt = (
            f"Add a '{sensor_type}' sensor named '{name}' to models/urdf/humanoid.urdf (or the "
            f"appropriate MJCF, per scripts/build_model.py): a <site> at approximately world "
            f"position ({world_pos[0]:.4f}, {world_pos[1]:.4f}, {world_pos[2]:.4f}), attached to (or "
            f"the nearest sensible parent of) body '{body_name}', converted to that body's local "
            f"frame. Add the matching <sensor> element referencing the site, matching this repo's "
            f"existing sensor/site conventions if any exist. Then rebuild the model "
            f"(scripts/build_model.py) so it takes effect."
        )
        self.pick_button.setChecked(False)
        self.sensor_pick_requested.emit(prompt)

    def _unproject_pick(self, pixel: QPoint) -> tuple[np.ndarray, str] | None:
        """Exact world-space 3D point under a clicked pixel, using MuJoCo's own segmentation buffer
        (which geom) and depth buffer (how far along the view axis), rather than reimplementing
        MuJoCo's ray/geom intersection math by hand. Mirrors the technique MuJoCo's own C viewer
        uses for click-picking."""
        import mujoco

        if self._env is None or self._renderer is None:
            return None
        label_w, label_h = self.image_label.width(), self.image_label.height()
        pixmap = self.image_label.pixmap()
        if pixmap is None or pixmap.isNull():
            return None
        # The rendered image is letterboxed (KeepAspectRatio) inside the label -- map the click
        # from label coordinates back to the actual _VIEW_W x _VIEW_H render.
        scale = min(label_w / _VIEW_W, label_h / _VIEW_H)
        off_x, off_y = (label_w - _VIEW_W * scale) / 2, (label_h - _VIEW_H * scale) / 2
        px = int((pixel.x() - off_x) / scale)
        py = int((pixel.y() - off_y) / scale)
        if not (0 <= px < _VIEW_W and 0 <= py < _VIEW_H):
            return None

        camera = self._active_camera()
        model, data = self._env.unwrapped.model, self._env.unwrapped.data

        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(data, camera=camera)
        seg = self._renderer.render()
        geom_id = int(seg[py, px, 0])
        self._renderer.disable_segmentation_rendering()
        if geom_id < 0:
            self._render_frame()
            return None

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(data, camera=camera)
        depth = self._renderer.render()
        self._renderer.disable_depth_rendering()
        self._render_frame()  # restore the normal (non-segmentation/depth) view

        scene = self._renderer.scene
        cam0 = scene.camera[0]
        cam_pos, forward, up = np.array(cam0.pos), np.array(cam0.forward), np.array(cam0.up)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        fovy_rad = math.radians(model.vis.global_.fovy)
        tan_half = math.tan(fovy_rad / 2)
        aspect = _VIEW_W / _VIEW_H
        ndc_x = (px / _VIEW_W - 0.5) * 2
        ndc_y = (0.5 - py / _VIEW_H) * 2
        ray_dir = forward + right * (ndc_x * aspect * tan_half) + up * (ndc_y * tan_half)
        ray_dir /= np.linalg.norm(ray_dir)
        depth_along_axis = float(depth[py, px])
        cos_angle = float(np.dot(ray_dir, forward))
        if cos_angle <= 1e-6:
            return None
        world_pos = cam_pos + ray_dir * (depth_along_axis / cos_angle)

        body_id = int(model.geom_bodyid[geom_id]) if 0 <= geom_id < model.ngeom else -1
        body_name = model.body(body_id).name if body_id >= 0 else "world"
        return world_pos, body_name
