"""Training Mission Control -- native desktop window for tuning hyperparameters, watching multiple
robots train, and running a single-robot camera test, across every training pipeline in this repo.

Usage:
    python simulation/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
SIM_ROOT = DASHBOARD_DIR.parent
for p in (DASHBOARD_DIR, SIM_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from PyQt6.QtCore import QProcess, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from agent_dock import AgentDockedPage
from ai_activity import AIActivityPanel
from command_palette import CommandPalette, PaletteAction
from config_editor import ConfigEditor
from curriculum_panel import CurriculumPanel
from diagnostics import DiagnosticsPanel
from discovery import RunSummary, discover_runs
from pipelines import PIPELINES, PipelineAdapter
from resources import read_cpu_ram, read_gpu
from robot_panel import RobotPanel
from environment_panel import EnvironmentTab
from stats_view import StatsView
from test_run import TestRunWorker
from theme import BG, BORDER, MUTED

_REFRESH_MS = 5000
_VIEWPORT_STYLE = f"background: {BG}; color: {MUTED}; border: 1px solid {BORDER}; border-radius: 6px;"


class TestRunTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker: TestRunWorker | None = None
        self._pipeline: PipelineAdapter | None = None
        self._run: RunSummary | None = None
        self._checkpoints: list[tuple[int, str]] = []  # (step, checkpoint_path), ascending -- slider index into this

        layout = QVBoxLayout(self)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Model (checkpoint):"))
        self.checkpoint_slider = QSlider(Qt.Orientation.Horizontal)
        self.checkpoint_slider.setMinimum(0)
        self.checkpoint_slider.setMaximum(0)
        self.checkpoint_slider.setEnabled(False)
        self.checkpoint_slider.valueChanged.connect(self._update_checkpoint_label)
        controls.addWidget(self.checkpoint_slider, stretch=1)
        self.checkpoint_label = QLabel("—")
        self.checkpoint_label.setMinimumWidth(90)
        controls.addWidget(self.checkpoint_label)
        self.start_button = QPushButton("Run test rollout")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.setEnabled(False)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        layout.addLayout(controls)

        self.status_label = QLabel("Select a run and checkpoint, then Run test rollout.")
        layout.addWidget(self.status_label)

        images = QSplitter(Qt.Orientation.Horizontal)
        self.ext_label = QLabel("External view")
        self.ext_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ext_label.setStyleSheet(_VIEWPORT_STYLE)
        self.ext_label.setMinimumSize(200, 150)
        self.pov_label = QLabel("Head-camera POV")
        self.pov_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pov_label.setStyleSheet(_VIEWPORT_STYLE)
        self.pov_label.setMinimumSize(200, 150)
        images.addWidget(self.ext_label)
        images.addWidget(self.pov_label)
        layout.addWidget(images, stretch=1)

        stats_box = QGroupBox("Live stats")
        stats_form = QFormLayout()
        self.stat_labels: dict[str, QLabel] = {}
        for key in ("episode", "step", "reward", "episode_reward", "stage", "attached", "success", "ee_to_cube_dist"):
            label = QLabel("—")
            self.stat_labels[key] = label
            stats_form.addRow(key, label)
        stats_box.setLayout(stats_form)
        layout.addWidget(stats_box)

    def set_context(self, pipeline: PipelineAdapter, run: RunSummary | None) -> None:
        self.stop()
        self._pipeline = pipeline
        self._run = run
        self._checkpoints = [
            (cp.step, str(cp.checkpoint_path))
            for cp in (run.checkpoints if run is not None else [])
            if cp.checkpoint_path and cp.checkpoint_path.is_file()
        ]
        capable = pipeline.live_preview_env_factory is not None
        count = len(self._checkpoints)
        self.checkpoint_slider.blockSignals(True)
        self.checkpoint_slider.setMaximum(max(count - 1, 0))
        self.checkpoint_slider.setEnabled(count > 0)
        if count > 0:
            self.checkpoint_slider.setValue(count - 1)  # latest checkpoint by default
        self.checkpoint_slider.blockSignals(False)
        self._update_checkpoint_label()
        self.start_button.setEnabled(capable and count > 0)
        if not capable:
            self.status_label.setText("Test Run needs a pipeline with a local env factory (MuJoCo pipelines only).")
        elif run is None:
            self.status_label.setText("Select a run first.")
        elif count == 0:
            self.status_label.setText("No checkpoints with a saved .zip found for this run yet.")
        else:
            self.status_label.setText("Ready.")

    def _update_checkpoint_label(self) -> None:
        if not self._checkpoints:
            self.checkpoint_label.setText("—")
            return
        step, _path = self._checkpoints[self.checkpoint_slider.value()]
        self.checkpoint_label.setText(f"step {step:,}")

    def start(self) -> None:
        if self._pipeline is None or self._worker is not None or not self._checkpoints:
            return
        _step, checkpoint_path = self._checkpoints[self.checkpoint_slider.value()]
        self._worker = TestRunWorker(self._pipeline, Path(checkpoint_path))
        self._worker.frames_ready.connect(self._on_frames)
        self._worker.stats_ready.connect(self._on_stats)
        self._worker.status_changed.connect(self.status_label.setText)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)
            self._worker = None
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(bool(self._checkpoints))

    def _on_worker_finished(self) -> None:
        self._worker = None
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(bool(self._checkpoints))

    def _on_frames(self, ext_image, pov_image) -> None:
        self.ext_label.setPixmap(QPixmap.fromImage(ext_image).scaled(
            self.ext_label.width(), self.ext_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))
        self.pov_label.setPixmap(QPixmap.fromImage(pov_image).scaled(
            self.pov_label.width(), self.pov_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))

    def _on_stats(self, stats: dict) -> None:
        for key, label in self.stat_labels.items():
            value = stats.get(key)
            if isinstance(value, float):
                label.setText(f"{value:.3f}")
            else:
                label.setText(str(value))


_NAV_PAGES = ["Overview", "Training", "Curriculum", "Environment", "Robot", "Diagnostics", "AI Activity"]

_TRAINING_ADDENDUM = (
    "In this tab you're helping tune PPO hyperparameters and reward weighting for whichever "
    "pipeline/run is currently selected (see the dashboard-context line on each message). Those "
    "live in the pipeline's config_yaml_path (PPO hyperparams) and env_config_yaml_path's reward: "
    "block (simulation/dashboard/pipelines.py has the exact paths) -- edit those YAML files "
    "directly and the dashboard's Training tab will pick up the change within a few seconds on its "
    "own, no extra step needed. Curriculum (what stage/difficulty episodes start at) has its own "
    "dedicated Curriculum tab and agent -- redirect curriculum-specific requests there if the user "
    "seems to want that tab instead."
)
_CURRICULUM_ADDENDUM = (
    "In this tab you're helping control the currently selected pipeline's training curriculum -- "
    "the settings (env_config_yaml_path's curriculum: block, simulation/dashboard/pipelines.py has "
    "the exact path) that decide what stage/difficulty each episode starts at while the robot is "
    "learning (e.g. what fraction of episodes start already mid-task vs. from scratch, and how that "
    "anneals over training -- see the YAML's own inline comments for the reasoning already recorded "
    "there before changing it). The user wants to drive this tab mainly through you: edit the YAML "
    "directly and the Curriculum tab picks up the change within a few seconds on its own."
)
_SIMULATION_ADDENDUM = (
    "In this tab (\"Environment\") you're helping build/tune environments -- the table/bin/object/"
    "lighting domain-randomization ranges the currently selected pipeline resets into (its "
    "scene_config_path, see simulation/dashboard/pipelines.py). Environment *presets* live under "
    "simulation/config/environments/<scene>/<name>.yaml (simulation/dashboard/environments.py); "
    "edit those, not the pipeline's live scene file directly, unless the user is asking you to "
    "Activate one for real. If genuinely new scene geometry (not just numeric ranges) is needed, "
    "you have full repo access to touch scripts/build_model.py / the MJCF scene too. This tab's "
    "interactive 3D view (mujoco_viewer.py) also lets the user click a point on the robot to place a "
    "new sensor: when a message here starts with 'Add a ... sensor named ... to models/urdf/"
    "humanoid.urdf ...', that's this flow -- add the <site>/<sensor> element as described, then run "
    "scripts/build_model.py to rebuild."
)
_OVERVIEW_ADDENDUM = (
    "In this tab you're helping the user understand training progress -- run stats, checkpoints, "
    "reward curves, the latest test-rollout video, all for whichever pipeline/run is currently "
    "selected. You have full repo access like a terminal Claude Code session, so you can also just "
    "go make changes (e.g. to the pipeline's YAML config) if that's what's being asked, not only "
    "explain things."
)
_DIAGNOSTICS_ADDENDUM = (
    "In this tab you're helping interpret self-monitoring reports (analysis_*.md in the selected "
    "run's directory) and robustness-evaluation results (multi-seed success/reward stats) for the "
    "currently selected pipeline/run, and can act on what they show (e.g. adjusting reward weights "
    "in the relevant YAML) the same as a terminal session would."
)
_AI_ACTIVITY_ADDENDUM = (
    "This tab shows a combined log of every tool call every dashboard agent (Overview/Training/"
    "Curriculum/Simulation/Robot/Diagnostics/this one) has made. You can help the user make sense "
    "of what the other agents have been doing, or act yourself with the same full repo access they have."
)
_ROBOT_ADDENDUM = (
    "In this tab you're helping create/import robot embodiments. models/urdf/humanoid.urdf is the "
    "single source of truth every pipeline's model is built from (scripts/build_model.py). "
    "\"Create a new robot\" means authoring a new .urdf under models/urdf/ following that file's "
    "joint/link conventions -- you have full repo access, the same as a terminal Claude Code "
    "session. Note build_model.py currently hardcodes which URDF it reads, so swapping the active "
    "one is a deliberate edit to that script, not a dashboard button. This tab's interactive 3D view "
    "(mujoco_viewer.py) also lets the user click a point on the robot to place a new sensor: when a "
    "message here starts with 'Add a ... sensor named ... to models/urdf/humanoid.urdf ...', that's "
    "this flow -- add the <site>/<sensor> element at the given position (converted into the named "
    "body's local frame) as described, then run scripts/build_model.py to rebuild so it renders."
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Training Mission Control")
        self.resize(1360, 900)

        self._pipeline: PipelineAdapter = PIPELINES[0]
        self._current_run: RunSummary | None = None

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_top_bar())

        root = QHBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        outer.addLayout(root, stretch=1)

        # Left nav (page picker) instead of a top tab bar -- pipeline/run selection lives in the
        # top bar above instead, since it's a cross-cutting "what am I looking at" concern, not one
        # of the pages themselves.
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(200)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(12, 16, 12, 12)
        heading = QLabel("Navigate")
        heading.setObjectName("sidebarHeading")
        sidebar_layout.addWidget(heading)
        self.nav_list = QListWidget()
        for name in _NAV_PAGES:
            self.nav_list.addItem(QListWidgetItem(name))
        self.nav_list.setCurrentRow(0)
        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        sidebar_layout.addWidget(self.nav_list)
        root.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.stats_view = StatsView()
        self.stats_view._on_run_selected = self._on_run_selected
        self.config_editor = ConfigEditor()
        self.config_editor._on_run_launched = self._on_run_launched
        self.curriculum_panel = CurriculumPanel()
        self.simulation_tab = EnvironmentTab()
        self.robot_panel = RobotPanel()
        self.test_run_tab = TestRunTab()
        self.diagnostics_tab = DiagnosticsPanel()
        self.ai_activity = AIActivityPanel()

        # Every page gets its own dedicated, lazily-started agent docked at the bottom (agent_dock.py)
        # -- each connects only once you actually open that tab, so this costs nothing on pages you
        # never visit, but the assistant is back on every page (including Overview/Diagnostics/AI
        # Activity), matching the single always-there assistant this app had before the per-tab split.
        self.overview_page = AgentDockedPage(self.stats_view, _OVERVIEW_ADDENDUM, "Overview")
        self.training_page = AgentDockedPage(self.config_editor, _TRAINING_ADDENDUM, "Training")
        self.curriculum_page = AgentDockedPage(self.curriculum_panel, _CURRICULUM_ADDENDUM, "Curriculum")
        self.simulation_page = AgentDockedPage(self.simulation_tab, _SIMULATION_ADDENDUM, "Simulation")
        self.robot_page = AgentDockedPage(self.robot_panel, _ROBOT_ADDENDUM, "Robot")
        self.diagnostics_page = AgentDockedPage(self.diagnostics_tab, _DIAGNOSTICS_ADDENDUM, "Diagnostics")
        self.ai_activity_page = AgentDockedPage(self.ai_activity, _AI_ACTIVITY_ADDENDUM, "AI Activity")
        self._agent_pages = [
            self.overview_page, self.training_page, self.curriculum_page, self.simulation_page,
            self.robot_page, self.diagnostics_page, self.ai_activity_page,
        ]
        for page in self._agent_pages:
            page.agent_tab.worker.tool_started.connect(
                lambda name, summary, label=page.agent_label: self.ai_activity.log_tool(label, name, summary))
            page.agent_tab.worker.tool_result.connect(
                lambda preview, is_error, label=page.agent_label: self.ai_activity.log_result(label, preview, is_error))

        # The interactive 3D view's "Add sensor" click flow (mujoco_viewer.py) hands off a
        # ready-made edit prompt rather than writing the URDF/MJCF itself -- routed to each tab's
        # own docked agent, matching robot_panel.py's existing "structural edits go through the
        # agent" design.
        self.robot_panel.scene_view.sensor_pick_requested.connect(self.robot_page.agent_tab.submit_prompt)
        self.simulation_tab.scene_view.sensor_pick_requested.connect(self.simulation_page.agent_tab.submit_prompt)

        # Test Run is embedded in the Overview page (stacked under the checkpoint video) rather
        # than being its own page -- it's driven by Overview's own run selection, same as the video.
        self.stats_view.set_test_run_view(self.test_run_tab)

        for page in self._agent_pages:
            self.stack.addWidget(page)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(12, 12, 12, 12)
        content_layout.addWidget(self.stack)
        root.addWidget(content, stretch=1)

        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._refresh_runs)
        self.refresh_timer.start(_REFRESH_MS)

        self.resource_timer = QTimer(self)
        self.resource_timer.timeout.connect(self._update_resources)
        self.resource_timer.start(2000)
        self._update_resources()

        QShortcut(QKeySequence("Ctrl+K"), self, activated=self._open_command_palette)

        self._on_pipeline_changed(0)
        # setCurrentRow(0) above (nav_list already defaulting to row 0) doesn't emit
        # currentRowChanged since it's not an actual change, so _on_nav_changed -- and therefore
        # this page's ensure_agent_started() -- never runs for the initial page on its own.
        self.stack.setCurrentIndex(0)
        self.overview_page.ensure_agent_started()

    def _update_resources(self) -> None:
        cpu, ram = read_cpu_ram()
        text = f"CPU {cpu:.0f}%   RAM {ram:.0f}%"
        gpu = read_gpu()
        if gpu is not None:
            util, used_mb, total_mb = gpu
            text += f"   GPU {util:.0f}% ({used_mb / 1024:.1f}/{total_mb / 1024:.1f} GB)"
        self.resource_label.setText(text)

    def _open_command_palette(self) -> None:
        actions = [PaletteAction(f"Go to: {name}", (lambda n=name: self.nav_list.setCurrentRow(_NAV_PAGES.index(n))))
                   for name in _NAV_PAGES]
        actions += [PaletteAction(f"Switch pipeline: {p.label}", (lambda i=i: self.pipeline_combo.setCurrentIndex(i)))
                    for i, p in enumerate(PIPELINES)]
        actions += [
            PaletteAction("Test Run: run rollout", self.test_run_tab.start),
            PaletteAction("Test Run: stop", self.test_run_tab.stop),
            PaletteAction("Live Training View: start", self.simulation_tab.start),
            PaletteAction("Live Training View: stop", self.simulation_tab.stop),
            PaletteAction("Refresh runs now", self._refresh_runs),
        ]
        for page in self._agent_pages:
            actions += [
                PaletteAction(f"{page.agent_label} agent: new session", page.agent_tab._new_session),
                PaletteAction(f"{page.agent_label} agent: compact", page.agent_tab._on_compact),
            ]
        CommandPalette(actions, self).exec()

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("sidebar")  # reuses the same panel background/border as the side nav
        bar.setStyleSheet(f"QWidget#sidebar {{ border-right: none; border-bottom: 1px solid {BORDER}; }}")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 8, 16, 8)

        title = QLabel("TRAINING MISSION CONTROL")
        title.setObjectName("sidebarHeading")
        layout.addWidget(title)

        layout.addWidget(QLabel("/"))
        self.pipeline_combo = QComboBox()
        for pipeline in PIPELINES:
            self.pipeline_combo.addItem(pipeline.label)
            if not pipeline.available():
                self.pipeline_combo.setItemData(
                    self.pipeline_combo.count() - 1, pipeline.unavailable_reason, Qt.ItemDataRole.ToolTipRole,
                )
        self.pipeline_combo.currentIndexChanged.connect(self._on_pipeline_changed)
        layout.addWidget(self.pipeline_combo)

        layout.addSpacing(12)
        self.run_status_label = QLabel("no run selected")
        self.run_status_label.setObjectName("mutedLabel")
        layout.addWidget(self.run_status_label)

        layout.addStretch()
        self.resource_label = QLabel("")
        self.resource_label.setObjectName("mutedLabel")
        layout.addWidget(self.resource_label)
        return bar

    def _on_pipeline_changed(self, row: int) -> None:
        if row < 0:
            return
        self.simulation_tab.stop()
        self.test_run_tab.stop()
        self._pipeline = PIPELINES[row]
        self._current_run = None
        self.run_status_label.setText("no run selected")  # cleared here so a pipeline with zero
        # runs doesn't keep showing the *previous* pipeline's run (nothing else would reset it,
        # since _on_run_selected -- the only other writer -- won't fire if there's nothing to select)
        self.config_editor.set_pipeline(self._pipeline)
        self.curriculum_panel.set_context(self._pipeline, None)
        self.simulation_tab.set_context(self._pipeline, None)
        self.robot_panel.set_context(self._pipeline, None)
        for page in self._agent_pages:
            page.agent_tab.set_context(self._pipeline, None)
        self._refresh_runs()

    def _refresh_runs(self) -> None:
        runs = discover_runs(self._pipeline)
        selected_name = self._current_run.name if self._current_run else None
        self.stats_view.set_runs(runs, selected_name=selected_name)

    def _on_run_selected(self, run: RunSummary) -> None:
        self._current_run = run
        self.run_status_label.setText(f"{run.name} — {run.status}")
        self.curriculum_panel.set_context(self._pipeline, run)
        self.simulation_tab.set_context(self._pipeline, run)
        self.test_run_tab.set_context(self._pipeline, run)
        self.diagnostics_tab.set_context(self._pipeline, run)
        self.robot_panel.set_context(self._pipeline, run)
        for page in self._agent_pages:
            page.agent_tab.set_context(self._pipeline, run)
        if self.stack.currentWidget() is self.simulation_page:
            self.simulation_tab.start()

    def _on_run_launched(self, run_name: str) -> None:
        # A freshly-launched run's manifest.json doesn't exist yet; the periodic refresh will
        # pick it up once training's first checkpoint cycle writes it.
        self.nav_list.setCurrentRow(_NAV_PAGES.index("Overview"))

    def _on_nav_changed(self, index: int) -> None:
        # Live Training View is just polling two small files -- auto-start/stop it with page
        # visibility rather than requiring a button click. Test Run actually drives a rollout, so
        # it keeps its own explicit Start/Stop and only gets stopped (never auto-started) here --
        # it's embedded in Overview (see StatsView.set_test_run_view), not its own page, so its
        # visibility follows Overview's.
        self.stack.setCurrentIndex(index)
        current = self.stack.currentWidget()
        if current is self.simulation_page:
            self.simulation_tab.start()
        else:
            self.simulation_tab.stop()
        if current is not self.overview_page:
            self.test_run_tab.stop()
        if current is not self.diagnostics_page:
            self.diagnostics_tab.stop()
        if current in self._agent_pages:
            current.ensure_agent_started()

    def closeEvent(self, event) -> None:  # noqa: N802 -- Qt's naming convention
        self.simulation_tab.stop()
        self.test_run_tab.stop()
        self.diagnostics_tab.stop()
        for page in self._agent_pages:
            page.stop_agent()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    from theme import STYLESHEET
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
