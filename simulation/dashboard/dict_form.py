"""Generic auto-form: turn an arbitrary (possibly nested) YAML-loaded dict into an editable form,
and read it back. This is the one new primitive behind the Training tab's reward-weighting/
curriculum sections and the Simulation tab's per-environment domain-randomization sections -- those
blocks are large (~30 keys), pipeline-specific, and change over time as reward terms get added, so
hand-authoring one `pipelines.TunableParam` per key (config_editor.py's existing approach for the
small, stable PPO hyperparameter set) doesn't scale here. Numeric leaves get a generously-ranged
spinbox instead of curated per-key bounds -- a deliberate tradeoff of precision for not needing a
schema per pipeline.

Also provides the auto-refresh-without-clobbering-active-edits helper every panel using this needs:
`refresh_auto_form` re-reads values into existing widgets, skipping any widget the user currently has
focus in, so an external change (another save, an AI agent's Edit tool call) can't stomp on a value
that's mid-edit.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLineEdit, QSpinBox, QWidget

_INT_RANGE = 1_000_000_000
_FLOAT_RANGE = 1.0e9

FieldPath = tuple[str, ...]
# path -> (widget, kind); kind drives both how refresh_auto_form writes into the widget and how
# read_auto_form parses it back out.
FieldMap = dict[FieldPath, tuple[QWidget, str]]


def _get_path(data: dict, path: FieldPath, default=None):
    node = data
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def _set_path(data: dict, path: FieldPath, value) -> None:
    node = data
    for key in path[:-1]:
        if key not in node or not hasattr(node[key], "keys"):
            node[key] = {}
        node = node[key]
    node[path[-1]] = value


def _is_number_list(value) -> bool:
    return isinstance(value, list) and len(value) > 0 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)


def build_auto_form(data: dict, layout: QFormLayout, fields: FieldMap, path: FieldPath = ()) -> None:
    """Recursively walk `data`, adding one form row per leaf (one level of dict nesting becomes a
    nested QGroupBox, e.g. curriculum's mid_carry_pose_rad/near_dest_pose_rad sub-poses)."""
    for key, value in data.items():
        full_path = path + (key,)
        if isinstance(value, dict):
            box = QGroupBox(key)
            sub_layout = QFormLayout()
            box.setLayout(sub_layout)
            build_auto_form(value, sub_layout, fields, full_path)
            layout.addRow(box)
            continue
        if isinstance(value, bool):
            widget = QCheckBox()
            widget.setChecked(value)
            fields[full_path] = (widget, "bool")
        elif isinstance(value, int):
            widget = QSpinBox()
            widget.setRange(-_INT_RANGE, _INT_RANGE)
            widget.setValue(value)
            fields[full_path] = (widget, "int")
        elif isinstance(value, float):
            widget = QDoubleSpinBox()
            widget.setDecimals(6)
            widget.setRange(-_FLOAT_RANGE, _FLOAT_RANGE)
            widget.setSingleStep(max(abs(value) * 0.05, 0.001))
            widget.setValue(value)
            fields[full_path] = (widget, "float")
        elif _is_number_list(value):
            widget = QLineEdit(", ".join(str(v) for v in value))
            fields[full_path] = (widget, "number_list")
        elif isinstance(value, str):
            widget = QLineEdit(value)
            fields[full_path] = (widget, "str")
        else:
            continue  # unsupported leaf type (e.g. null) -- not editable here
        layout.addRow(key, widget)


def read_auto_form(fields: FieldMap) -> dict[FieldPath, object]:
    values: dict[FieldPath, object] = {}
    for path, (widget, kind) in fields.items():
        if kind == "bool":
            values[path] = widget.isChecked()
        elif kind in ("int", "float"):
            values[path] = widget.value()
        elif kind == "number_list":
            text = widget.text().strip()
            if not text:
                values[path] = []
                continue
            try:
                values[path] = [float(v.strip()) if "." in v else int(v.strip()) for v in text.split(",") if v.strip()]
            except ValueError:
                raise ValueError(f"'{'.'.join(path)}' must be a comma-separated list of numbers")
        else:  # str
            values[path] = widget.text()
    return values


def apply_auto_form_values(data: dict, values: dict[FieldPath, object]) -> None:
    for path, value in values.items():
        _set_path(data, path, value)


def refresh_auto_form(data: dict, fields: FieldMap) -> None:
    """Re-read `data` into already-built widgets, skipping any the user is actively editing."""
    for path, (widget, kind) in fields.items():
        if widget.hasFocus():
            continue
        value = _get_path(data, path)
        if value is None:
            continue
        if kind == "bool":
            widget.setChecked(bool(value))
        elif kind in ("int", "float"):
            if widget.value() != value:
                widget.setValue(value)
        elif kind == "number_list":
            text = ", ".join(str(v) for v in value)
            if widget.text() != text:
                widget.setText(text)
        else:
            if widget.text() != value:
                widget.setText(str(value))
