"""Environment tab (renamed from "Simulation"): the live multi-robot training view (LiveTrainingTab,
moved here from app.py) plus the environment-preset library (environments.py) -- build/tune/Activate
swappable environments (table/bin/object/lighting domain-randomization ranges), an interactive 3D
scene (mujoco_viewer.InteractiveMujocoView, shared with the Robot tab) for inspecting a preset before
committing to it, and a "Test domain randomization" button that resamples the live env (object pose/
lighting/friction -- see sim_env/domain_randomization.py) without leaving this tab. Activating a
preset is the literal link to training: it overwrites the pipeline's live scene config file, so the
very next reset/launch/live-tick reads it.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)
from ruamel.yaml import YAML

import dict_form
import environments
from discovery import RunSummary
from mujoco_viewer import InteractiveMujocoView
from pipelines import PipelineAdapter
from theme import ACCENT, MUTED

_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.indent(mapping=2, sequence=4, offset=2)

_VIEWPORT_STYLE = "border: 1px solid #333; border-radius: 6px;"


class LiveTrainingTab(QWidget):
    """Polls live_status.json + live/<camera>.jpg -- the files the training process itself writes
    per RUN_CONVENTION.md -- so this shows the literal policy being optimized right now, for both
    MuJoCo and Isaac Lab runs, without the dashboard spawning any simulation of its own. Isaac tasks
    with no camera (everything except Isaac-CameraPickPlace-Humanoid-v0) fall back to launching
    Isaac Sim's own native viewer, which already shows every parallel robot natively.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        from live_preview import LiveStatusPoller
        self._LiveStatusPoller = LiveStatusPoller
        self._poller = None
        self._pipeline: PipelineAdapter | None = None
        self._run: RunSummary | None = None
        self._isaac_process: QProcess | None = None
        self._camera_labels: dict[str, QLabel] = {}

        layout = QVBoxLayout(self)

        self.status_label = QLabel("Select a run.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.checkpoint_label = QLabel("")
        self.checkpoint_label.setObjectName("mutedLabel")
        layout.addWidget(self.checkpoint_label)

        self.cameras_row = QHBoxLayout()
        cameras_container = QWidget()
        cameras_container.setLayout(self.cameras_row)
        layout.addWidget(cameras_container, stretch=1)

        self.isaac_panel = QGroupBox("Isaac Lab native viewer")
        isaac_layout = QVBoxLayout()
        isaac_layout.addWidget(QLabel(
            "Isaac Sim renders every parallel robot in its own native window -- this launches that "
            "window directly. It's the only way to watch the three state-only Isaac tasks (no "
            "camera to poll here); an extra option alongside the camera feed above for the camera task."
        ))
        row = QHBoxLayout()
        row.addWidget(QLabel("num_envs:"))
        self.isaac_num_envs = QSpinBox()
        self.isaac_num_envs.setRange(1, 8192)
        self.isaac_num_envs.setValue(16)
        row.addWidget(self.isaac_num_envs)
        self.isaac_launch_button = QPushButton("Launch Isaac Sim Viewer")
        self.isaac_launch_button.clicked.connect(self._launch_isaac_viewer)
        row.addWidget(self.isaac_launch_button)
        row.addStretch()
        isaac_layout.addLayout(row)
        self.isaac_panel.setLayout(isaac_layout)
        self.isaac_panel.setVisible(False)
        layout.addWidget(self.isaac_panel)

    def set_context(self, pipeline: PipelineAdapter, run: RunSummary | None) -> None:
        self.stop()
        self._pipeline = pipeline
        self._run = run
        self.isaac_panel.setVisible(pipeline.view_scene_command is not None)
        self.isaac_launch_button.setEnabled(pipeline.available())
        self._clear_camera_labels()
        if run is None:
            self.status_label.setText("Select a run first.")
            self.checkpoint_label.setText("")
            return
        ckpt = run.latest_checkpoint
        self.checkpoint_label.setText(
            f"Latest saved checkpoint: step {ckpt.step:,}" if ckpt else "No checkpoints saved yet."
        )
        self.status_label.setText("Waiting for live status…")

    def start(self) -> None:
        if self._run is None or self._poller is not None:
            return
        self._poller = self._LiveStatusPoller(self._run.run_dir)
        self._poller.status_changed.connect(self._on_status)
        self._poller.frame_ready.connect(self._on_frame)
        self._poller.start()

    def stop(self) -> None:
        if self._poller is not None:
            self._poller.stop()
            self._poller.deleteLater()
            self._poller = None

    def _clear_camera_labels(self) -> None:
        for name in list(self._camera_labels):
            self._remove_camera(name)

    def _remove_camera(self, name: str) -> None:
        label = self._camera_labels.pop(name, None)
        if label is None:
            return
        box = label.parentWidget()
        self.cameras_row.removeWidget(box)
        box.deleteLater()

    def _ensure_camera_label(self, camera_name: str) -> QLabel:
        if camera_name in self._camera_labels:
            return self._camera_labels[camera_name]
        box = QGroupBox(camera_name)
        box_layout = QVBoxLayout()
        img_label = QLabel()
        img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_label.setStyleSheet(_VIEWPORT_STYLE)
        img_label.setMinimumSize(320, 240)
        box_layout.addWidget(img_label)
        box.setLayout(box_layout)
        self.cameras_row.addWidget(box)
        self._camera_labels[camera_name] = img_label
        return img_label

    def _on_status(self, status) -> None:
        if status is None or not status.is_fresh:
            self.status_label.setText("Not currently training.")
            return
        from datetime import datetime, timezone
        try:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(status.updated)).total_seconds()
        except ValueError:
            age = 0.0
        note = f" — {status.note}" if status.note else ""
        self.status_label.setText(
            f"Training live — step {status.step:,} — updated {age:.0f}s ago — engine: {status.sim_engine}{note}"
        )
        wanted = set(status.cameras)
        for name in list(self._camera_labels):
            if name not in wanted:
                self._remove_camera(name)
        for name in status.cameras:
            self._ensure_camera_label(name)

    def _on_frame(self, camera_name: str, image) -> None:
        label = self._camera_labels.get(camera_name)
        if label is None:
            return
        label.setPixmap(QPixmap.fromImage(image).scaled(
            label.width(), label.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))

    def _launch_isaac_viewer(self) -> None:
        if self._pipeline is None or self._pipeline.view_scene_command is None:
            return
        argv = self._pipeline.view_scene_command(self.isaac_num_envs.value())
        proc = QProcess(self)
        proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        proc.start(argv[0], argv[1:])
        self._isaac_process = proc
        self.status_label.setText(f"Launched: {' '.join(argv)}")


class EnvironmentTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None
        self._run: RunSummary | None = None
        self._preset_fields: dict_form.FieldMap = {}

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        # -- left: preset library ------------------------------------------------
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Environments"))
        self.active_label = QLabel("Active: —")
        self.active_label.setObjectName("mutedLabel")
        left_layout.addWidget(self.active_label)

        self.preset_list = QListWidget()
        self.preset_list.currentItemChanged.connect(self._on_preset_selected)
        left_layout.addWidget(self.preset_list, stretch=1)

        preset_buttons = QHBoxLayout()
        self.new_button = QPushButton("New")
        self.new_button.clicked.connect(self._on_new)
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(self._on_duplicate)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._on_delete)
        preset_buttons.addWidget(self.new_button)
        preset_buttons.addWidget(self.duplicate_button)
        preset_buttons.addWidget(self.delete_button)
        left_layout.addLayout(preset_buttons)

        self.activate_button = QPushButton("Activate (use for training)")
        self.activate_button.setStyleSheet(f"font-weight: 600; color: {ACCENT};")
        self.activate_button.clicked.connect(self._on_activate)
        left_layout.addWidget(self.activate_button)
        splitter.addWidget(left)

        # -- right: live view (top) + preview/editor (bottom) --------------------
        right_splitter = QSplitter(Qt.Orientation.Vertical)

        self.live_tab = LiveTrainingTab()
        right_splitter.addWidget(self.live_tab)

        bottom = QSplitter(Qt.Orientation.Horizontal)

        scene_box = QGroupBox("Interactive scene")
        scene_layout = QVBoxLayout()
        self.scene_view = InteractiveMujocoView()
        scene_layout.addWidget(self.scene_view, stretch=1)
        scene_buttons = QHBoxLayout()
        self.randomize_button = QPushButton("Test domain randomization")
        self.randomize_button.setToolTip(
            "Re-samples this environment's domain randomization (object pose, lighting, "
            "friction/mass -- see sim_env/domain_randomization.py) and shows the result live."
        )
        self.randomize_button.clicked.connect(self._on_test_randomization)
        scene_buttons.addWidget(self.randomize_button)
        scene_buttons.addStretch()
        scene_layout.addLayout(scene_buttons)
        scene_box.setLayout(scene_layout)
        bottom.addWidget(scene_box)

        edit_box = QGroupBox("Domain randomization / scene (auto-updates from disk)")
        edit_outer = QVBoxLayout()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        form_container = QWidget()
        self.preset_form_layout = QFormLayout(form_container)
        scroll.setWidget(form_container)
        edit_outer.addWidget(scroll)
        self.save_preset_button = QPushButton("Save this environment")
        self.save_preset_button.clicked.connect(self._on_save_preset)
        edit_outer.addWidget(self.save_preset_button)
        edit_box.setLayout(edit_outer)
        bottom.addWidget(edit_box)

        right_splitter.addWidget(bottom)
        right_splitter.setSizes([420, 320])
        splitter.addWidget(right_splitter)
        splitter.setSizes([260, 900])

        from PyQt6.QtCore import QTimer
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._auto_refresh)
        self._refresh_timer.start(1000)

    # -- context / lifecycle --------------------------------------------------

    def set_context(self, pipeline: PipelineAdapter, run: RunSummary | None) -> None:
        self._pipeline = pipeline
        self._run = run
        self.live_tab.set_context(pipeline, run)
        self.scene_view.set_pipeline(pipeline)
        self.randomize_button.setEnabled(pipeline.live_preview_env_factory is not None)
        supported = pipeline.scene_config_path is not None
        for w in (self.preset_list, self.new_button, self.duplicate_button, self.delete_button, self.activate_button):
            w.setEnabled(supported)
        self._reload_presets()

    def start(self) -> None:
        self.live_tab.start()

    def stop(self) -> None:
        self.live_tab.stop()

    # -- preset list ------------------------------------------------------------

    def _reload_presets(self) -> None:
        self.preset_list.blockSignals(True)
        self.preset_list.clear()
        if self._pipeline is not None and self._pipeline.scene_config_path is not None:
            active = environments.active_preset_name(self._pipeline)
            self.active_label.setText(f"Active: {active or '(unsaved / modified)'}")
            for name in environments.list_presets(self._pipeline):
                item = QListWidgetItem(name + ("  ★" if name == active else ""))
                item.setData(Qt.ItemDataRole.UserRole, name)
                self.preset_list.addItem(item)
            if self.preset_list.count():
                self.preset_list.setCurrentRow(0)
        else:
            self.active_label.setText("Active: — (not supported for this pipeline)")
        self.preset_list.blockSignals(False)
        self._on_preset_selected()

    def _selected_name(self) -> str | None:
        item = self.preset_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_preset_selected(self, *_args) -> None:
        for row in range(self.preset_form_layout.rowCount()):
            self.preset_form_layout.removeRow(0)
        self._preset_fields.clear()
        name = self._selected_name()
        if self._pipeline is None or name is None:
            return
        data = environments.load_preset(self._pipeline, name)
        dict_form.build_auto_form(data, self.preset_form_layout, self._preset_fields)

    def _auto_refresh(self) -> None:
        if self._pipeline is None or not self._preset_fields:
            return
        name = self._selected_name()
        if name is None:
            return
        data = environments.load_preset(self._pipeline, name)
        dict_form.refresh_auto_form(data, self._preset_fields)

    # -- actions ------------------------------------------------------------

    def _on_new(self) -> None:
        if self._pipeline is None:
            return
        name, ok = QInputDialog.getText(self, "New environment", "Name:")
        name = name.strip()
        if not ok or not name:
            return
        # Seeded from the current selection (or the live scene file) rather than empty, so it
        # starts with the full schema instead of a blank form that would wipe everything on Activate.
        base_name = self._selected_name() or environments.DEFAULT_PRESET
        if environments.preset_path(self._pipeline, base_name).is_file():
            environments.duplicate_preset(self._pipeline, base_name, name)
        else:
            environments.save_preset(self._pipeline, name, {})
        self._reload_presets()

    def _on_duplicate(self) -> None:
        src = self._selected_name()
        if self._pipeline is None or src is None:
            return
        name, ok = QInputDialog.getText(self, "Duplicate environment", "New name:", text=f"{src}_copy")
        name = name.strip()
        if not ok or not name:
            return
        environments.duplicate_preset(self._pipeline, src, name)
        self._reload_presets()

    def _on_delete(self) -> None:
        name = self._selected_name()
        if self._pipeline is None or name is None:
            return
        if QMessageBox.question(self, "Delete environment", f"Delete '{name}'?") != QMessageBox.StandardButton.Yes:
            return
        environments.delete_preset(self._pipeline, name)
        self._reload_presets()

    def _on_activate(self) -> None:
        name = self._selected_name()
        if self._pipeline is None or name is None:
            return
        environments.activate_preset(self._pipeline, name)
        self._reload_presets()

    def _on_save_preset(self) -> None:
        name = self._selected_name()
        if self._pipeline is None or name is None:
            return
        try:
            data = environments.load_preset(self._pipeline, name)
            dict_form.apply_auto_form_values(data, dict_form.read_auto_form(self._preset_fields))
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        environments.save_preset(self._pipeline, name, data)
        self._reload_presets()

    def _on_test_randomization(self) -> None:
        self.scene_view.resample_domain_randomization()
