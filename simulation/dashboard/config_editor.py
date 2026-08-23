"""Tune & Launch tab: a form generated from the selected pipeline's `tunable_params`, pre-filled
from its YAML config. Saving edits the YAML in place -- the same file these pipelines' READMEs and
years of tuning-rationale comments already assume gets hand-edited before each run, so edits go
through ruamel.yaml's round-trip mode specifically to preserve those comments rather than a plain
yaml.safe_dump, which would silently delete them.

"Launch new run" saves the form, then starts the pipeline's launch_command as a QProcess, streaming
output into a log pane -- the same thing running the script from a terminal would do, just clicked
instead of typed.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QProcess, QTimer, Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedSeq

import dict_form
from pipelines import PipelineAdapter, TunableParam
from theme import ACCENT

_AUTO_REFRESH_MS = 1000

_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.indent(mapping=2, sequence=4, offset=2)


def _get_path(data: dict, path: tuple[str, ...], default=None):
    node = data
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _sorted_by_weight(reward: dict) -> dict:
    """Reward-box display order: highest weight first (largest bonus down to steepest penalty),
    not YAML declaration order -- non-numeric leaves (e.g. nested dicts, if any) sort last, in
    their original relative order."""
    def key(item):
        _name, value = item
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return (0, -value) if is_number else (1, 0)
    return dict(sorted(reward.items(), key=key))


def _set_path(data: dict, path: tuple[str, ...], value) -> None:
    node = data
    for key in path[:-1]:
        if key not in node or not hasattr(node[key], "keys"):
            node[key] = {}
        node = node[key]
    node[path[-1]] = value


class ConfigEditor(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None
        self._fields: dict[tuple[str, ...], QWidget] = {}
        self._process: QProcess | None = None
        self._on_run_launched = None  # set by MainWindow, called with the new run name

        # Reward auto-form (dict_form.py) -- built fresh each set_pipeline() call, kept live via
        # _auto_refresh() so external edits (hand-editing the YAML, an AI agent's Edit tool call)
        # show up here within a few seconds without a manual reload.
        self._reward_fields: dict_form.FieldMap = {}

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer_layout.addWidget(scroll)
        scroll_body = QWidget()
        scroll.setWidget(scroll_body)
        layout = QVBoxLayout(scroll_body)

        self.availability_label = QLabel("")
        self.availability_label.setWordWrap(True)
        self.availability_label.setStyleSheet(f"color: {ACCENT}; font-weight: 600;")
        self.availability_label.setVisible(False)
        layout.addWidget(self.availability_label)

        # Reward weighting -- auto-form (dict_form.py) over the whole reward: block of the
        # pipeline's env_config_yaml_path, only shown for pipelines that have one (see pipelines.py).
        # Unlike the curated network/training fields below (in the Launch box), this block is large
        # and pipeline-specific, so every numeric leaf is exposed rather than a hand-picked subset.
        # Curriculum has its own dedicated tab (curriculum_panel.py) rather than living here too,
        # since it's a distinct lever.
        self.reward_box = QGroupBox("Reward weighting (auto-updates from disk)")
        self.reward_form_layout = QFormLayout()
        self.reward_box.setLayout(self.reward_form_layout)
        self.reward_box.setVisible(False)
        layout.addWidget(self.reward_box)
        layout.addStretch()

        # Save/Launch/log stay outside the scroll area (fixed at the bottom) rather than scrolling
        # away with a long parameter list -- they should always be reachable without scrolling down
        # past 50+ reward/curriculum fields first.
        save_row = QHBoxLayout()
        self.save_button = QPushButton("Save config")
        self.save_button.clicked.connect(self._save)
        save_row.addWidget(self.save_button)
        save_row.addStretch()
        outer_layout.addLayout(save_row)

        # Network/training parameters (params_box) used to be its own box above the reward form;
        # moved here, sharing this box's 2-column grid with the launch settings (run name/
        # timesteps/num_envs), since both are "what should this run be" settings read right before
        # clicking Launch -- not something to scroll past first.
        launch_box = QGroupBox("Network / training parameters + Launch")
        launch_v = QVBoxLayout()
        launch_box.setLayout(launch_v)
        self.params_grid = QGridLayout()
        self.params_grid.setColumnStretch(1, 1)
        self.params_grid.setColumnStretch(3, 1)
        launch_v.addLayout(self.params_grid)

        self.run_name_edit = QLineEdit()
        self.timesteps_spin = QSpinBox()
        self.timesteps_spin.setRange(1_000, 100_000_000)
        self.timesteps_spin.setSingleStep(10_000)
        self.timesteps_spin.setValue(2_000_000)
        self.num_envs_spin = QSpinBox()
        self.num_envs_spin.setRange(1, 8192)
        self.num_envs_spin.setValue(64)
        # Populated into params_grid alongside the pipeline's tunable_params on every
        # set_pipeline() call -- see the grid-fill loop there.
        self._launch_fields: list[tuple[str, QWidget]] = [
            ("Run name", self.run_name_edit),
            ("Timesteps (CLI)", self.timesteps_spin),
            ("Parallel envs (--num_envs)", self.num_envs_spin),
        ]

        self.launch_button = QPushButton("Save + Launch new run")
        self.launch_button.clicked.connect(self._launch)
        launch_v.addWidget(self.launch_button)

        outer_layout.addWidget(launch_box)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setPlaceholderText("Launch output appears here.")
        outer_layout.addWidget(self.log_view, stretch=1)

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._auto_refresh)
        self._refresh_timer.start(_AUTO_REFRESH_MS)

    # -- pipeline switching -------------------------------------------------

    def set_pipeline(self, pipeline: PipelineAdapter) -> None:
        self._pipeline = pipeline
        available = pipeline.available()
        self.availability_label.setVisible(not available)
        self.availability_label.setText(pipeline.unavailable_reason if not available else "")

        self.run_name_edit.setVisible(pipeline.supports_run_name)
        self.run_name_edit.setEnabled(pipeline.supports_run_name)
        self.num_envs_spin.setVisible(pipeline.supports_num_envs)
        self.timesteps_spin.setVisible(pipeline.supports_run_name)  # timesteps is a CLI arg only for mujoco

        self._clear_grid(self.params_grid)
        self._fields.clear()

        # Launch settings first, then network/training params -- both fill the same 2-column grid
        # (label, field, label, field per row) rather than each getting its own single-column list.
        row_items: list[tuple[str, QWidget]] = list(self._launch_fields)
        cfg = self._load_yaml(pipeline.config_yaml_path)
        for param in pipeline.tunable_params:
            widget = self._make_field(param, cfg)
            self._fields[param.yaml_path] = widget
            row_items.append((param.label, widget))

        for i, (label_text, widget) in enumerate(row_items):
            grid_row, col_pair = divmod(i, 2)
            self.params_grid.addWidget(QLabel(label_text), grid_row, col_pair * 2)
            self.params_grid.addWidget(widget, grid_row, col_pair * 2 + 1)

        for row in range(self.reward_form_layout.rowCount()):
            self.reward_form_layout.removeRow(0)
        self._reward_fields.clear()

        env_cfg = self._load_yaml(pipeline.env_config_yaml_path) if pipeline.env_config_yaml_path else {}
        reward = env_cfg.get("reward") if isinstance(env_cfg.get("reward"), dict) else None
        self.reward_box.setVisible(bool(reward))
        if reward:
            dict_form.build_auto_form(_sorted_by_weight(reward), self.reward_form_layout, self._reward_fields, ("reward",))

        can_launch = available
        self.save_button.setEnabled(True)
        self.launch_button.setEnabled(can_launch)

    def _auto_refresh(self) -> None:
        # Re-read the env config off disk and push fresh values into the reward form, skipping any
        # field the user currently has focus in -- picks up external edits (an AI agent's Edit tool
        # call, hand-editing the YAML, another Save) without a manual reload.
        if self._pipeline is None or self._pipeline.env_config_yaml_path is None:
            return
        if not self._reward_fields:
            return
        env_cfg = self._load_yaml(self._pipeline.env_config_yaml_path)
        dict_form.refresh_auto_form(env_cfg, self._reward_fields)

    def _clear_grid(self, grid: QGridLayout) -> None:
        """Empties a QGridLayout for a rebuild. Labels are recreated fresh each call and deleted
        here; the persistent launch-setting widgets (run_name_edit etc.) are only detached from the
        layout, not deleted, since __init__ owns their lifetime and set_pipeline() re-adds them."""
        persistent = {widget for _, widget in self._launch_fields}
        while grid.count():
            item = grid.takeAt(0)
            widget = item.widget()
            if widget is None:
                continue
            if widget in persistent:
                widget.setParent(None)
            else:
                widget.deleteLater()

    def _load_yaml(self, path: Path | None) -> dict:
        if path is None or not path.is_file():
            return {}
        with path.open(encoding="utf-8") as f:
            return _yaml.load(f) or {}

    def _make_field(self, param: TunableParam, cfg: dict) -> QWidget:
        value = _get_path(cfg, param.yaml_path, param.default)
        if param.kind == "float":
            widget = QDoubleSpinBox()
            widget.setDecimals(param.decimals)
            widget.setRange(param.minimum, param.maximum)
            widget.setSingleStep(param.step)
            widget.setValue(float(value) if value is not None else 0.0)
            return widget
        if param.kind == "int":
            widget = QSpinBox()
            widget.setRange(int(param.minimum), int(param.maximum))
            widget.setSingleStep(int(param.step) or 1)
            widget.setValue(int(value) if value is not None else 0)
            return widget
        # int_list -- simple comma-separated editor, e.g. "128, 128"
        widget = QLineEdit()
        widget.setText(", ".join(str(v) for v in (value or [])))
        return widget

    def _read_field(self, param: TunableParam, fields: dict[tuple[str, ...], QWidget]):
        widget = fields[param.yaml_path]
        if param.kind in ("float", "int"):
            return widget.value()
        text = widget.text().strip()
        if not text:
            return []
        try:
            return [int(v.strip()) for v in text.split(",") if v.strip()]
        except ValueError:
            raise ValueError(f"'{param.label}' must be a comma-separated list of integers, e.g. 128, 128")

    # -- actions --------------------------------------------------------

    def _save(self) -> bool:
        if self._pipeline is None:
            return False
        try:
            self._save_group(self._pipeline.config_yaml_path, self._pipeline.tunable_params, self._fields)
            if self._reward_fields:
                env_cfg = self._load_yaml(self._pipeline.env_config_yaml_path)
                dict_form.apply_auto_form_values(env_cfg, dict_form.read_auto_form(self._reward_fields))
                with self._pipeline.env_config_yaml_path.open("w", encoding="utf-8") as f:
                    _yaml.dump(env_cfg, f)
                self.log_view.appendPlainText(f"Saved {self._pipeline.env_config_yaml_path}")
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid value", str(exc))
            return False
        return True

    def _save_group(self, path: Path, params: list[TunableParam], fields: dict[tuple[str, ...], QWidget]) -> None:
        cfg = self._load_yaml(path)
        for param in params:
            value = self._read_field(param, fields)
            if param.kind == "int_list":
                # Wrap in a flow-style CommentedSeq -- a plain list here would round-trip as a
                # block-style sequence (one item per line), inconsistent with how these files
                # already write net_arch as `[128, 128]`.
                seq = CommentedSeq(value)
                seq.fa.set_flow_style()
                value = seq
            _set_path(cfg, param.yaml_path, value)
        with path.open("w", encoding="utf-8") as f:
            _yaml.dump(cfg, f)
        self.log_view.appendPlainText(f"Saved {path}")

    def _launch(self) -> None:
        if self._pipeline is None or not self._save():
            return
        if not self._pipeline.available():
            QMessageBox.warning(self, "Unavailable", self._pipeline.unavailable_reason)
            return
        run_name = self.run_name_edit.text().strip() or "run"
        timesteps = self.timesteps_spin.value()
        num_envs = self.num_envs_spin.value() if self._pipeline.supports_num_envs else 0
        argv = self._pipeline.launch_command(run_name, timesteps, num_envs)

        self.log_view.appendPlainText(f"$ {' '.join(argv)}")
        proc = QProcess(self)
        proc.setWorkingDirectory(str(Path(__file__).resolve().parent.parent))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(lambda: self._on_output(proc))
        proc.finished.connect(lambda code, _status: self.log_view.appendPlainText(f"[exited with code {code}]"))
        proc.start(argv[0], argv[1:])
        self._process = proc
        if self._on_run_launched:
            self._on_run_launched(run_name)

    def _on_output(self, proc: QProcess) -> None:
        data = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data:
            self.log_view.appendPlainText(data.rstrip("\n"))
