"""Robot tab: a file library + AI-authoring chat over models/urdf/*.urdf, the single source of
truth for robot geometry/joint layout every pipeline's model is built from (see
scripts/build_model.py's module docstring), plus an interactive 3D view of the currently active
model (mujoco_viewer.InteractiveMujocoView, shared with the Environment tab) for posing joints,
switching camera views, and placing new sensors by clicking a point on the robot. Structural model
edits (new URDF files, adding the sensor a click just picked, joint/link changes) still go through
this tab's own agent (see app.py) rather than dashboard code -- no CAD/kinematics-editing UI exists
here beyond that live view; building one is out of scope for this pass. "Create a new robot" is a
chat request to that agent, which has the same file/shell access a terminal Claude Code session would.

build_model.py hardcodes URDF_PATH to models/urdf/humanoid.urdf rather than reading a configurable
name, so unlike environments.py's presets there is no safe "Activate" here -- swapping the file
build_model.py reads would require changing that script too, which is real surgery on the one file
every pipeline's physics is verified against. This panel is intentionally read/import/preview only;
actually switching the active robot is left as a manual, deliberate edit (by hand or by the agent),
not a one-click dashboard action.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mujoco_viewer import InteractiveMujocoView
from pipelines import PipelineAdapter, SIM_ROOT

ROBOT_DIR = SIM_ROOT / "models" / "urdf"
ACTIVE_ROBOT_NAME = "humanoid.urdf"  # build_model.py's hardcoded URDF_PATH


class RobotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pipeline: PipelineAdapter | None = None

        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Robot models (models/urdf/)"))
        self.active_label = QLabel(f"Active (build_model.py): {ACTIVE_ROBOT_NAME}")
        self.active_label.setObjectName("mutedLabel")
        self.active_label.setWordWrap(True)
        left_layout.addWidget(self.active_label)

        self.robot_list = QListWidget()
        left_layout.addWidget(self.robot_list, stretch=1)

        buttons = QHBoxLayout()
        self.import_button = QPushButton("Import…")
        self.import_button.setToolTip("Copy an existing MJCF/URDF file into models/urdf/.")
        self.import_button.clicked.connect(self._on_import)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self._reload)
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.refresh_button)
        left_layout.addLayout(buttons)

        note = QLabel(
            "\"Create a new robot\" isn't a form here -- ask the agent below, e.g. \"create a new "
            "URDF with a longer forearm link\". It has full repo access, the same as a terminal "
            "Claude Code session."
        )
        note.setWordWrap(True)
        note.setObjectName("mutedLabel")
        left_layout.addWidget(note)
        splitter.addWidget(left)

        right = QGroupBox("Interactive scene")
        right_layout = QVBoxLayout()
        self.scene_view = InteractiveMujocoView()
        right_layout.addWidget(self.scene_view, stretch=1)
        info = QLabel(
            "Shows the CURRENTLY ACTIVE model (models/mjcf/scene.xml, built from humanoid.urdf) -- "
            "there's no per-file view since build_model.py always reads the one hardcoded URDF "
            "path, not the file selected on the left."
        )
        info.setWordWrap(True)
        info.setObjectName("mutedLabel")
        right_layout.addWidget(info)
        right.setLayout(right_layout)
        splitter.addWidget(right)
        splitter.setSizes([300, 700])

        self._reload()

    def set_context(self, pipeline: PipelineAdapter, run=None) -> None:
        self._pipeline = pipeline
        self.scene_view.set_pipeline(pipeline)

    def _reload(self) -> None:
        self.robot_list.clear()
        if not ROBOT_DIR.is_dir():
            return
        for path in sorted(ROBOT_DIR.glob("*.urdf")):
            label = path.name + ("  ★ active" if path.name == ACTIVE_ROBOT_NAME else "")
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.robot_list.addItem(item)

    def _on_import(self) -> None:
        path_str, _filter = QFileDialog.getOpenFileName(self, "Import robot model", "", "Robot models (*.urdf *.xml)")
        if not path_str:
            return
        src = Path(path_str)
        ROBOT_DIR.mkdir(parents=True, exist_ok=True)
        dest = ROBOT_DIR / src.name
        if dest.is_file() and QMessageBox.question(self, "Overwrite?", f"{dest.name} already exists. Overwrite?") != QMessageBox.StandardButton.Yes:
            return
        dest.write_bytes(src.read_bytes())
        self._reload()

