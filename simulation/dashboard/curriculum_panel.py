"""Curriculum tab: an editable form over the currently selected pipeline's `curriculum:` block --
the settings that control what stage/difficulty the robot starts each episode at while learning
(e.g. pick_place_env.yaml's start_attached_prob anneal -- see that file's own comments for the
hard-won reasoning behind curriculum design in this repo). Split out of the Training tab into its
own dedicated page (with its own dedicated AI agent, see app.py) since it's a distinct lever from
PPO hyperparameters/reward weighting, and the intent is to drive it primarily through that agent
rather than by hand.

Auto-form (dict_form.py) rather than a hand-listed set of fields, same reasoning as Training's
reward-weighting form: curriculum schemas differ per pipeline and grow over time, so every numeric
leaf is exposed instead of a hand-picked subset that would go stale.
"""

from __future__ import annotations

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget
from ruamel.yaml import YAML

import dict_form
from pipelines import PipelineAdapter

_AUTO_REFRESH_MS = 1000

_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.indent(mapping=2, sequence=4, offset=2)


class CurriculumPanel(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None
        self._fields: dict_form.FieldMap = {}

        outer = QVBoxLayout(self)

        self.status_label = QLabel("Select a pipeline with a curriculum to edit it here.")
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer.addWidget(scroll, stretch=1)
        box = QGroupBox("Curriculum (auto-updates from disk)")
        self.form_layout = QFormLayout()
        box.setLayout(self.form_layout)
        scroll.setWidget(box)

        save_row = QHBoxLayout()
        self.save_button = QPushButton("Save curriculum")
        self.save_button.clicked.connect(self._save)
        save_row.addWidget(self.save_button)
        save_row.addStretch()
        outer.addLayout(save_row)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._auto_refresh)
        self._refresh_timer.start(_AUTO_REFRESH_MS)

    def set_context(self, pipeline: PipelineAdapter, run=None) -> None:
        self._pipeline = pipeline
        self._reload()

    def _reload(self) -> None:
        for row in range(self.form_layout.rowCount()):
            self.form_layout.removeRow(0)
        self._fields.clear()

        curriculum = self._read_curriculum()
        if self._pipeline is None or self._pipeline.env_config_yaml_path is None:
            self.status_label.setText("This pipeline has no env config to hold a curriculum.")
        elif not curriculum:
            self.status_label.setText(f"No curriculum: block found in {self._pipeline.env_config_yaml_path}.")
        elif set(curriculum.keys()) <= {"enabled"} and not curriculum.get("enabled", True):
            # Not a loading bug -- some pipelines (e.g. camera_approach_only, an ablation task)
            # deliberately disable curriculum entirely, so their curriculum: block really is just
            # this one flag. Say so explicitly rather than silently showing a single checkbox.
            self.status_label.setText(
                f"Curriculum is disabled for this pipeline ({self._pipeline.env_config_yaml_path} "
                "only has curriculum.enabled: false) -- nothing more to show unless it's turned on."
            )
        else:
            self.status_label.setText(f"Editing curriculum: in {self._pipeline.env_config_yaml_path}.")
        if curriculum:
            dict_form.build_auto_form(curriculum, self.form_layout, self._fields, ("curriculum",))
        self.save_button.setEnabled(bool(curriculum))

    def _read_curriculum(self) -> dict | None:
        if self._pipeline is None or self._pipeline.env_config_yaml_path is None:
            return None
        cfg = self._load_yaml()
        curriculum = cfg.get("curriculum")
        return curriculum if isinstance(curriculum, dict) else None

    def _load_yaml(self) -> dict:
        path = self._pipeline.env_config_yaml_path
        if path is None or not path.is_file():
            return {}
        with path.open(encoding="utf-8") as f:
            return _yaml.load(f) or {}

    def _auto_refresh(self) -> None:
        if not self._fields or self._pipeline is None or self._pipeline.env_config_yaml_path is None:
            return
        cfg = self._load_yaml()
        dict_form.refresh_auto_form(cfg, self._fields)

    def _save(self) -> None:
        if self._pipeline is None or self._pipeline.env_config_yaml_path is None or not self._fields:
            return
        try:
            cfg = self._load_yaml()
            dict_form.apply_auto_form_values(cfg, dict_form.read_auto_form(self._fields))
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return
        with self._pipeline.env_config_yaml_path.open("w", encoding="utf-8") as f:
            _yaml.dump(cfg, f)
        self.status_label.setText(f"Saved curriculum: to {self._pipeline.env_config_yaml_path}.")
