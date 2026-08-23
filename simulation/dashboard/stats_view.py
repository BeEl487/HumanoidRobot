"""Overview tab: runs on the left, the selected run's latest checkpoint video on the right, every
tensorboard metric it has along the bottom (auto-ranged, scrollable left-to-right). Reward sits in
the main run-table column alongside success rate, not just success rate."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QUrl, Qt
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QHeaderView,
    QLabel,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import process_control
from discovery import RunSummary, read_all_scalars

_COLUMNS = ["Run", "Status", "Progress", "Step", "FPS", "ETA", "Reward", "Success rate", "Updated"]
_METRICS_COLUMNS = 3

# Must happen before any PlotWidget is constructed -- matches the dark/amber palette the rest of
# this project's dashboards (generate_camera_dashboard.py etc.) already use, so a plot doesn't
# show up as a jarring white rectangle against the app's dark theme (see app.py's stylesheet).
pg.setConfigOptions(background="#12171f", foreground="#9aa3b2", antialias=True)


class StatsView(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._runs: list[RunSummary] = []
        self._selected_name: str | None = None
        self._on_run_selected = None  # set by MainWindow
        self._plot_widgets: dict[str, QGroupBox] = {}  # tag -> its box (contains one pg.PlotWidget)
        # Run names this dashboard session has paused via the right-click menu -- see
        # process_control.py's module docstring for why this is tracked here rather than read back
        # from the OS (Windows doesn't report process suspension through psutil reliably).
        self._paused_runs: set[str] = set()
        # (run name, run.updated) of what's currently rendered -- lets a periodic table refresh
        # skip re-rendering (which would otherwise restart the video and rebuild every plot every
        # few seconds) unless the selected run's data has actually changed.
        self._rendered_signature: tuple[str, str] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        self.table = QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self._handle_selection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_run_context_menu)
        runs_box = QGroupBox("Runs")
        runs_layout = QVBoxLayout(runs_box)
        runs_layout.addWidget(self.table)

        self.detail_label = QLabel("Select a run to see its video and metrics.")
        self.detail_label.setObjectName("detailLabel")
        self.tiers_label = QLabel("")
        self.tiers_label.setObjectName("mutedLabel")
        self.tiers_label.setWordWrap(True)
        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumSize(360, 260)
        self.video_widget.setVisible(False)
        self.video_placeholder = QLabel("No checkpoint video yet.")
        self.video_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_placeholder.setObjectName("videoPlaceholder")
        self.audio_output = QAudioOutput()
        self.audio_output.setVolume(0.0)
        self.media_player = QMediaPlayer()
        self.media_player.setVideoOutput(self.video_widget)
        self.media_player.setAudioOutput(self.audio_output)
        video_top = QWidget()
        video_top_layout = QVBoxLayout(video_top)
        video_top_layout.setContentsMargins(0, 0, 0, 0)
        video_top_layout.addWidget(self.detail_label)
        video_top_layout.addWidget(self.tiers_label)
        video_top_layout.addWidget(self.video_widget, stretch=1)
        video_top_layout.addWidget(self.video_placeholder, stretch=1)

        # Test Run (a live single-checkpoint rollout: checkpoint slider, live stats, video views) is
        # embedded here too, stacked under the checkpoint video -- set via set_test_run_view() once
        # MainWindow constructs it, since it's driven by this tab's own run selection.
        self.right_column = QSplitter(Qt.Orientation.Vertical)
        self.right_column.addWidget(video_top)

        # A grid of boxes (wrapping every _METRICS_COLUMNS plots into a new row) rather than one
        # long horizontally-scrolling strip -- each metric reads as its own box, and the area
        # scrolls vertically as more metrics are added instead of sideways.
        self.metrics_grid = QGridLayout()
        for col in range(_METRICS_COLUMNS):
            self.metrics_grid.setColumnStretch(col, 1)
        metrics_container = QWidget()
        metrics_container.setLayout(self.metrics_grid)
        self.metrics_area = QScrollArea()
        self.metrics_area.setWidgetResizable(True)
        self.metrics_area.setWidget(metrics_container)
        self.metrics_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.metrics_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.metrics_placeholder = QLabel("No tensorboard metrics found for this run yet.")
        self.metrics_placeholder.setObjectName("mutedLabel")
        metrics_tab = QWidget()
        metrics_tab_layout = QVBoxLayout(metrics_tab)
        metrics_tab_layout.addWidget(self.metrics_placeholder)
        metrics_tab_layout.addWidget(self.metrics_area)

        # Video and metrics swap via tabs -- self.right_column (checkpoint video + selected-run
        # text + the embedded Test Run's checkpoint slider/live stats/video views, all of it) is
        # itself tab 0's content, so switching to "Training Metrics" takes over the *entire* pane
        # rather than metrics staying squeezed into whatever space is left over.
        self.video_metrics_tabs = QTabWidget()
        self.video_metrics_tabs.addTab(self.right_column, "Latest Checkpoint Video")
        self.video_metrics_tabs.addTab(metrics_tab, "Training Metrics")

        top_splitter = QSplitter(Qt.Orientation.Horizontal)
        top_splitter.addWidget(runs_box)
        top_splitter.addWidget(self.video_metrics_tabs)
        top_splitter.setSizes([460, 560])
        outer.addWidget(top_splitter)

    def set_test_run_view(self, test_run_widget: QWidget) -> None:
        self.right_column.addWidget(test_run_widget)
        self.right_column.setSizes([320, 260])

    def set_runs(self, runs: list[RunSummary], selected_name: str | None = None) -> None:
        self._runs = runs
        self.table.setRowCount(len(runs))
        for row, run in enumerate(runs):
            status_text = "paused" if run.name in self._paused_runs else run.status
            values = [
                run.name,
                status_text,
                f"{run.progress_pct:.0f}%",
                f"{run.latest_step:,}",
                f"{run.fps:.0f}" if run.fps is not None else "—",
                _fmt_eta(run.eta_seconds),
                f"{run.latest_mean_reward:.2f}" if run.latest_mean_reward is not None else "—",
                f"{run.latest_success_rate * 100:.0f}%" if run.latest_success_rate is not None else "—",
                run.updated or "—",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 1:
                    item.setForeground(_status_color(status_text))
                self.table.setItem(row, col, item)

        # Resolve which run should end up selected: the one named `selected_name` if it still
        # exists, else the previously-selected run by name (so a periodic refresh doesn't yank
        # the selection elsewhere), else row 0 -- runs sort most-recently-updated first, so that's
        # "the latest run for this task" (the auto-select-latest-run behavior).
        target_name = selected_name or self._selected_name
        if not any(r.name == target_name for r in runs):
            target_name = runs[0].name if runs else None
        target_row = next((i for i, r in enumerate(runs) if r.name == target_name), -1)

        # Qt's itemSelectionChanged doesn't fire when the row *index* is unchanged even though the
        # *run* at that index just changed (e.g. switching pipelines while row 0 was already
        # selected) -- reselect quietly and notify explicitly instead of relying on that signal.
        self.table.blockSignals(True)
        if target_row >= 0:
            self.table.selectRow(target_row)
        else:
            self.table.clearSelection()
        self.table.blockSignals(False)
        self._render_selected()
        if target_name != self._selected_name:
            self._selected_name = target_name
            if target_row >= 0 and self._on_run_selected:
                self._on_run_selected(runs[target_row])

    def _handle_selection(self) -> None:
        # Only reached via a genuine user click (set_runs's own reselection is signal-blocked).
        row = self.table.currentRow()
        if not (0 <= row < len(self._runs)):
            return
        self._selected_name = self._runs[row].name
        self._render_selected()
        if self._on_run_selected:
            self._on_run_selected(self._runs[row])

    def _on_run_context_menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        if not (0 <= row < len(self._runs)):
            return
        run = self._runs[row]
        is_paused = run.name in self._paused_runs

        menu = QMenu(self)
        checkpoint_action = menu.addAction("Checkpoint now")
        checkpoint_action.triggered.connect(lambda: self._checkpoint_now(run))
        menu.addSeparator()
        if is_paused:
            resume_action = menu.addAction("Resume run")
            resume_action.triggered.connect(lambda: self._resume_run(run))
        else:
            pause_action = menu.addAction("Pause run")
            pause_action.triggered.connect(lambda: self._pause_run(run))
        menu.addSeparator()
        end_action = menu.addAction("End run")
        end_action.triggered.connect(lambda: self._end_run(run))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _checkpoint_now(self, run: RunSummary) -> None:
        # Fire-and-forget: just writes CHECKPOINT_REQUEST.flag (process_control.py) -- the live
        # training process (if any) polls for and consumes it on its own next _on_step, no way to
        # confirm receipt from here. A stopped run just gets a harmless unread flag file.
        process_control.request_checkpoint(run.run_dir)
        QMessageBox.information(
            self, "Checkpoint requested",
            f'Asked "{run.name}" to checkpoint now (checkpoint + eval + video + dashboard update). '
            "If it's not currently training, this has no effect and the request is just left "
            "unread on disk.",
        )

    def _pause_run(self, run: RunSummary) -> None:
        count = process_control.pause_run(run.name)
        if count == 0:
            QMessageBox.information(
                self, "Pause run",
                f'No live process found for "{run.name}". It may have already finished or '
                "already be stopped -- only training started from a terminal on this machine "
                "can be controlled here.",
            )
            return
        self._paused_runs.add(run.name)

    def _resume_run(self, run: RunSummary) -> None:
        count = process_control.resume_run(run.name)
        self._paused_runs.discard(run.name)
        if count == 0:
            QMessageBox.information(
                self, "Resume run",
                f'No live process found for "{run.name}" to resume -- it may have already been '
                "ended outside this dashboard.",
            )

    def _end_run(self, run: RunSummary) -> None:
        reply = QMessageBox.question(
            self, "End run",
            f'End "{run.name}"? This kills the training process outright -- there is no graceful '
            "shutdown, so anything since its last periodic checkpoint is lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        count = process_control.end_run(run.name)
        self._paused_runs.discard(run.name)
        if count == 0:
            QMessageBox.information(
                self, "End run",
                f'No live process found for "{run.name}" -- it may have already finished or '
                "already be stopped.",
            )

    def _render_selected(self) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._runs)):
            self._rendered_signature = None
            self.media_player.stop()
            self._clear_plots()
            self.detail_label.setText("Select a run to see its video and metrics.")
            self.tiers_label.setText("")
            self.video_widget.setVisible(False)
            self.video_placeholder.setVisible(True)
            self.metrics_placeholder.setVisible(True)
            self.metrics_area.setVisible(False)
            return

        run = self._runs[row]
        progress = (
            f"{run.name} — {run.status} — {run.latest_step:,} / {run.total_steps:,} steps"
            if run.total_steps else f"{run.name} — {run.status} — {run.latest_step:,} steps"
        )
        if run.fps is not None:
            progress += f"  ·  {run.fps:.0f} fps"
        eta_text = _fmt_eta(run.eta_seconds)
        if eta_text != "—":
            progress += f"  ·  ETA {eta_text}"
        self.detail_label.setText(progress)
        self.tiers_label.setText(_checkpoint_tiers_text(run))

        signature = (run.name, run.updated)
        if signature == self._rendered_signature:
            return  # same run, no new data since last render -- don't restart the video/replot
        self._rendered_signature = signature

        video_path = run.latest_video_path
        self.video_widget.setVisible(video_path is not None)
        self.video_placeholder.setVisible(video_path is None)
        self.media_player.stop()
        if video_path is not None:
            self.media_player.setSource(QUrl.fromLocalFile(str(video_path)))
            self.media_player.play()

        self._clear_plots()
        scalars = read_all_scalars(run.run_dir)
        first_plot = None
        index = 0
        for tag in sorted(scalars):
            points = scalars[tag]
            if not points:
                continue
            box = QGroupBox(tag)
            box_layout = QVBoxLayout(box)
            plot = pg.PlotWidget()
            plot.setMinimumSize(280, 200)
            plot.showGrid(x=True, y=True, alpha=0.2)
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            plot.plot(xs, ys, pen=pg.mkPen(width=2))
            plot.autoRange()  # fit the selected run's own data, not a leftover range from another run
            if first_plot is None:
                first_plot = plot
            else:
                plot.setXLink(first_plot)
            box_layout.addWidget(plot)
            row_i, col_i = divmod(index, _METRICS_COLUMNS)
            self.metrics_grid.addWidget(box, row_i, col_i)
            self._plot_widgets[tag] = box
            index += 1
        self.metrics_placeholder.setVisible(not scalars)
        self.metrics_area.setVisible(bool(scalars))

    def _clear_plots(self) -> None:
        for box in self._plot_widgets.values():
            self.metrics_grid.removeWidget(box)
            box.deleteLater()
        self._plot_widgets.clear()


def _checkpoint_tiers_text(run: RunSummary) -> str:
    """Checkpoint tiering (RUN_CONVENTION.md doesn't mandate separate best_reward/best_success/
    latest checkpoint files -- every checkpoint is already kept forever -- so this surfaces the
    tiers as a read of the existing manifest data instead of asking training scripts to duplicate
    files into a checkpoints/best_reward/ style layout)."""
    parts = [f"Latest: step {run.latest_step:,}"]
    best_reward = run.best_reward_checkpoint
    if best_reward is not None:
        parts.append(f"Best reward: step {best_reward.step:,} ({best_reward.mean_reward:.2f})")
    best_success = run.best_success_checkpoint
    if best_success is not None:
        parts.append(f"Best success: step {best_success.step:,} ({best_success.success_rate * 100:.0f}%)")
    return "  ·  ".join(parts)


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds < 0:  # seconds!=seconds catches NaN
        return "—"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours:02d}h"


def _status_color(status: str):
    from PyQt6.QtGui import QColor
    return QColor({
        "running": "#34c98f",
        "done": "#5b8ff2",
        "stopped": "#e2a33d",
        "paused": "#b98ff2",
        "unknown": "#7d879a",
    }.get(status, "#7d879a"))
