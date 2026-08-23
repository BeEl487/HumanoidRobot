"""Diagnostics page: renders the self-monitoring analysis reports training already writes
(simulation/training/pick_place/self_monitor.py's write_analysis_report -- reward/success trend,
behavior-fraction breakdown by failure mode, entropy-collapse check, stall verdict) for whichever
run is selected in Overview, plus an on-demand multi-seed robustness evaluation of that run's latest
checkpoint (see robustness_eval.py). Both surface real data -- the analysis reports already exist on
disk, the robustness numbers come from actually running the checkpoint -- neither is a placeholder.
"""

from __future__ import annotations

import pathlib
import re

from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtCore import Qt

from discovery import RunSummary
from pipelines import PipelineAdapter
from robustness_eval import DEFAULT_EPISODES_PER_SEED, DEFAULT_SEEDS, RobustnessWorker

_STEP_RE = re.compile(r"analysis_(\d+)\.md$")


class DiagnosticsPanel(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None
        self._run: RunSummary | None = None
        self._worker: RobustnessWorker | None = None

        outer = QVBoxLayout(self)
        heading = QLabel("Diagnostics")
        heading.setObjectName("detailLabel")
        outer.addWidget(heading)

        split = QSplitter(Qt.Orientation.Horizontal)

        analysis_box = QGroupBox("Self-Monitoring Analysis")
        analysis_layout = QVBoxLayout(analysis_box)
        report_row = QHBoxLayout()
        report_row.addWidget(QLabel("Report:"))
        self.report_combo = QComboBox()
        self.report_combo.currentIndexChanged.connect(self._render_selected)
        report_row.addWidget(self.report_combo, stretch=1)
        analysis_layout.addLayout(report_row)
        self.viewer = QTextBrowser()
        analysis_layout.addWidget(self.viewer, stretch=1)
        split.addWidget(analysis_box)

        robustness_box = QGroupBox("Robustness (multi-seed evaluation)")
        robustness_layout = QVBoxLayout(robustness_box)
        robustness_layout.addWidget(QLabel(
            "Re-runs the latest checkpoint across several seeds -- a single lucky/unlucky seed "
            "can look like real progress or regression otherwise."
        ))
        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Seeds:"))
        self.seeds_spin = QSpinBox()
        self.seeds_spin.setRange(2, 20)
        self.seeds_spin.setValue(DEFAULT_SEEDS)
        settings_row.addWidget(self.seeds_spin)
        settings_row.addWidget(QLabel("Episodes/seed:"))
        self.episodes_spin = QSpinBox()
        self.episodes_spin.setRange(1, 20)
        self.episodes_spin.setValue(DEFAULT_EPISODES_PER_SEED)
        settings_row.addWidget(self.episodes_spin)
        self.run_button = QPushButton("Run robustness eval")
        self.run_button.clicked.connect(self._start_robustness)
        settings_row.addWidget(self.run_button)
        settings_row.addStretch()
        robustness_layout.addLayout(settings_row)
        self.robustness_view = QTextBrowser()
        self.robustness_view.setPlaceholderText("No robustness eval run yet.")
        robustness_layout.addWidget(self.robustness_view, stretch=1)
        split.addWidget(robustness_box)

        split.setSizes([560, 440])
        outer.addWidget(split, stretch=1)

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)
            self._worker = None

    def set_context(self, pipeline: PipelineAdapter, run: RunSummary | None) -> None:
        self.stop()
        self._pipeline = pipeline
        self._run = run
        self.robustness_view.clear()
        self.run_button.setEnabled(
            pipeline.live_preview_env_factory is not None
            and run is not None and run.latest_checkpoint is not None
            and run.latest_checkpoint.checkpoint_path is not None
        )

        self.report_combo.blockSignals(True)
        self.report_combo.clear()
        reports = []
        if run is not None and run.run_dir.is_dir():
            reports = sorted(run.run_dir.glob("analysis_*.md"), key=_step_of, reverse=True)
        for path in reports:
            self.report_combo.addItem(f"step {_step_of(path):,}", str(path))
        self.report_combo.blockSignals(False)
        if reports:
            self.report_combo.setCurrentIndex(0)
        self._render_selected()

    def _render_selected(self) -> None:
        path = self.report_combo.currentData()
        if not path:
            self.viewer.setMarkdown(
                "No self-monitoring analysis report yet for this run.\n\n"
                "These are written periodically during training (see `analysis_freq` in the "
                "pipeline's config) -- pick a different run, or wait for the next analysis cycle."
            )
            return
        try:
            text = pathlib.Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            self.viewer.setMarkdown(f"Couldn't read {path}: {exc}")
            return
        self.viewer.setMarkdown(text)

    def _start_robustness(self) -> None:
        if self._worker is not None or self._pipeline is None or self._run is None:
            return
        checkpoint = self._run.latest_checkpoint
        if checkpoint is None or checkpoint.checkpoint_path is None:
            return
        self.robustness_view.clear()
        self.robustness_view.append(f"Evaluating {checkpoint.checkpoint_path.name} …")
        self.run_button.setEnabled(False)
        self._worker = RobustnessWorker(
            self._pipeline, checkpoint.checkpoint_path,
            n_seeds=self.seeds_spin.value(), episodes_per_seed=self.episodes_spin.value(),
        )
        self._worker.seed_done.connect(self._on_seed_done)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _on_seed_done(self, seed: int, mean_reward: float, success_rate: float) -> None:
        self.robustness_view.append(f"seed {seed}: reward {mean_reward:.2f}, success {success_rate * 100:.0f}%")

    def _on_finished(self, aggregate: dict) -> None:
        self.robustness_view.append(
            f"\nAcross {aggregate['n_seeds']} seeds:\n"
            f"  reward: {aggregate['mean_reward']:.2f} ± {aggregate['reward_std']:.2f}\n"
            f"  success: {aggregate['mean_success'] * 100:.0f}% ± {aggregate['success_std'] * 100:.0f}pp"
        )

    def _on_error(self, message: str) -> None:
        self.robustness_view.append(f"Error: {message}")

    def _on_worker_thread_finished(self) -> None:
        self._worker = None
        self.run_button.setEnabled(True)


def _step_of(path) -> int:
    match = _STEP_RE.search(str(path))
    return int(match.group(1)) if match else 0
