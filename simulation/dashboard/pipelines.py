"""Registry of training pipelines the dashboard can browse/tune/launch.

This is the extensibility point: add a new pipeline by adding one PipelineAdapter to PIPELINES.
Nothing else in the dashboard needs to change -- discovery.py, config_editor.py, stats_view.py,
live_preview.py and test_run.py all work off this registry rather than hardcoding a pipeline list.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

SIM_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = SIM_ROOT.parent

# training/*.py imports each other as `training.xxx` / `sim_env.xxx` top-level packages, relying on
# SIM_ROOT being on sys.path (see e.g. training/camera_pick_place/rgbd_automation.py's own imports).
# Match that convention here so the reused factories/constants below resolve the same way.
if str(SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SIM_ROOT))


@dataclass(frozen=True)
class TunableParam:
    """One editable field in the pre-run config form, addressing a key path into the pipeline's
    YAML config (e.g. ("policy_kwargs", "net_arch", "pi"))."""

    yaml_path: tuple[str, ...]
    label: str
    kind: Literal["float", "int", "int_list"]
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.001
    decimals: int = 6
    default: object = None


@dataclass(frozen=True)
class PipelineAdapter:
    id: str
    label: str
    runs_root: Path
    config_yaml_path: Path
    manifest_kind: Literal["mujoco_manifest", "isaac_tfevents"]
    tunable_params: list[TunableParam]
    launch_command: Callable[[str, int, int], list[str]]  # (run_name, timesteps, num_envs) -> argv
    live_preview_env_factory: Callable[[], object] | None
    supports_run_name: bool = True
    supports_num_envs: bool = False
    available: Callable[[], bool] = lambda: True
    unavailable_reason: str = ""
    # Only set for pipelines whose multi-robot view is a separate native window rather than a
    # tiled render this app builds itself (Isaac Sim's own GUI already shows every parallel env).
    view_scene_command: Callable[[int], list[str]] | None = None
    # Curriculum/reward-weighting live in a separate file from the PPO hyperparameters above --
    # its `curriculum:`/`reward:` blocks are exposed as auto-forms (dict_form.py) rather than
    # hand-listed TunableParams, since they're large and pipeline-specific. None for pipelines with
    # nothing curriculum/reward-like to tune.
    env_config_yaml_path: Path | None = None
    # The scene/domain-randomization file (table/bin/object/lighting jitter ranges) this pipeline's
    # env reads at reset time -- the basis for the Simulation tab's environment-preset library
    # (environments.py). None for pipelines with no equivalent (e.g. Isaac Lab tasks today).
    scene_config_path: Path | None = None


def _isaaclab_sh() -> Path | None:
    for candidate in (REPO_ROOT / "isaaclab.sh", REPO_ROOT / "isaaclab.bat"):
        if candidate.is_file():
            return candidate
    found = shutil.which("isaaclab.sh") or shutil.which("isaaclab.bat")
    return Path(found) if found else None


# ---------------------------------------------------------------------------
# MuJoCo / SB3 -- Camera Pick-Place (RGB-D)
# ---------------------------------------------------------------------------

def _camera_pick_place_launch(run_name: str, timesteps: int, _num_envs: int) -> list[str]:
    script = SIM_ROOT / "training" / "camera_pick_place" / "train_rgbd_pick_place.py"
    return [sys.executable, str(script), "--run-name", run_name, "--timesteps", str(timesteps)]


def _camera_pick_place_env_factory():
    # Reuse the exact env construction checkpoints are evaluated with, so the live preview and
    # test-run views always match what training actually optimizes against.
    from training.camera_pick_place.rgbd_automation import eval_env
    return eval_env()


# Both camera_pick_place and pick_place task SuctionPickPlaceEnv, sharing pick_place_scene.yaml
# (hardcoded as SuctionPickPlaceEnv's SCENE_CONFIG_PATH, not passed per-instance) and
# pick_place_env.yaml's curriculum/reward blocks -- see environments.py/config_editor.py for how
# those get exposed as auto-forms instead of hand-listed here.
_PICK_PLACE_SCENE = SIM_ROOT / "config" / "pick_place_scene.yaml"

CAMERA_PICK_PLACE = PipelineAdapter(
    id="camera_pick_place",
    label="MuJoCo — Camera Pick-Place (RGB-D)",
    runs_root=SIM_ROOT / "training" / "camera_pick_place" / "runs",
    config_yaml_path=SIM_ROOT / "config" / "camera_rgbd_pick_place_train.yaml",
    manifest_kind="mujoco_manifest",
    tunable_params=[
        TunableParam(("learning_rate",), "Learning rate", "float", 1e-6, 1.0, 1e-5, 6, 3e-4),
        TunableParam(("ent_coef",), "Entropy coefficient", "float", 0.0, 1.0, 1e-4, 5, 0.0),
        TunableParam(("n_steps",), "n_steps (per env)", "int", 8, 8192, 8, 0, 64),
        TunableParam(("batch_size",), "Batch size", "int", 8, 8192, 8, 0, 64),
        TunableParam(("n_envs",), "Parallel envs", "int", 1, 64, 1, 0, 1),
        TunableParam(("policy_kwargs", "net_arch", "pi"), "Policy net layers", "int_list", default=[64, 64]),
        TunableParam(("policy_kwargs", "net_arch", "vf"), "Value net layers", "int_list", default=[64, 64]),
    ],
    env_config_yaml_path=SIM_ROOT / "config" / "pick_place_env.yaml",
    scene_config_path=_PICK_PLACE_SCENE,
    launch_command=_camera_pick_place_launch,
    live_preview_env_factory=_camera_pick_place_env_factory,
    supports_run_name=True,
    supports_num_envs=False,
)


# ---------------------------------------------------------------------------
# MuJoCo / SB3 -- Camera Approach-Only (RGB-D, distance-to-cube reward ablation)
# ---------------------------------------------------------------------------

def _camera_approach_only_launch(run_name: str, timesteps: int, _num_envs: int) -> list[str]:
    script = SIM_ROOT / "training" / "camera_approach_only" / "train_camera_approach_only.py"
    return [sys.executable, str(script), "--run-name", run_name, "--timesteps", str(timesteps)]


def _camera_approach_only_env_factory():
    from training.camera_pick_place.rgbd_automation import eval_env
    env_config_path = SIM_ROOT / "config" / "camera_approach_only_env.yaml"
    return eval_env(env_config_path, enable_camera_occlusion_penalty=False, close_approach_range_m_override=None)


CAMERA_APPROACH_ONLY = PipelineAdapter(
    id="camera_approach_only",
    label="MuJoCo — Camera Approach-Only (RGB-D)",
    runs_root=SIM_ROOT / "training" / "camera_approach_only" / "runs",
    config_yaml_path=SIM_ROOT / "config" / "camera_approach_only_train.yaml",
    manifest_kind="mujoco_manifest",
    tunable_params=[
        TunableParam(("learning_rate",), "Learning rate", "float", 1e-6, 1.0, 1e-5, 6, 3e-4),
        TunableParam(("ent_coef",), "Entropy coefficient", "float", 0.0, 1.0, 1e-4, 5, 0.0),
        TunableParam(("n_steps",), "n_steps (per env)", "int", 8, 8192, 8, 0, 64),
        TunableParam(("batch_size",), "Batch size", "int", 8, 8192, 8, 0, 64),
        TunableParam(("n_envs",), "Parallel envs", "int", 1, 64, 1, 0, 1),
        TunableParam(("policy_kwargs", "net_arch", "pi"), "Policy net layers", "int_list", default=[64, 64]),
        TunableParam(("policy_kwargs", "net_arch", "vf"), "Value net layers", "int_list", default=[64, 64]),
    ],
    env_config_yaml_path=SIM_ROOT / "config" / "camera_approach_only_env.yaml",
    scene_config_path=_PICK_PLACE_SCENE,
    launch_command=_camera_approach_only_launch,
    live_preview_env_factory=_camera_approach_only_env_factory,
    supports_run_name=True,
    supports_num_envs=False,
)


# ---------------------------------------------------------------------------
# MuJoCo / SB3 -- Suction Pick-Place (state-only, no camera)
# ---------------------------------------------------------------------------

def _pick_place_launch(run_name: str, timesteps: int, _num_envs: int) -> list[str]:
    script = SIM_ROOT / "training" / "pick_place" / "train_ppo_pick_place.py"
    return [sys.executable, str(script), "--run-name", run_name, "--timesteps", str(timesteps)]


def _pick_place_env_factory():
    from sim_env.suction_pick_place_env import SuctionPickPlaceEnv
    return SuctionPickPlaceEnv(eval_mode=True)


PICK_PLACE = PipelineAdapter(
    id="pick_place",
    label="MuJoCo — Suction Pick-Place (state)",
    runs_root=SIM_ROOT / "training" / "pick_place" / "runs",
    config_yaml_path=SIM_ROOT / "config" / "train_pick_place_ppo.yaml",
    manifest_kind="mujoco_manifest",
    tunable_params=[
        TunableParam(("learning_rate",), "Learning rate", "float", 1e-6, 1.0, 1e-5, 6, 3e-4),
        TunableParam(("ent_coef",), "Entropy coefficient", "float", 0.0, 1.0, 1e-4, 5, 0.0),
        TunableParam(("n_steps",), "n_steps (per env)", "int", 8, 8192, 8, 0, 2048),
        TunableParam(("batch_size",), "Batch size", "int", 8, 8192, 8, 0, 64),
        TunableParam(("n_envs",), "Parallel envs", "int", 1, 64, 1, 0, 1),
        TunableParam(("policy_kwargs", "net_arch", "pi"), "Policy net layers", "int_list", default=[64, 64]),
        TunableParam(("policy_kwargs", "net_arch", "vf"), "Value net layers", "int_list", default=[64, 64]),
    ],
    env_config_yaml_path=SIM_ROOT / "config" / "pick_place_env.yaml",
    scene_config_path=_PICK_PLACE_SCENE,
    launch_command=_pick_place_launch,
    live_preview_env_factory=_pick_place_env_factory,
    supports_run_name=True,
    supports_num_envs=False,
)


# ---------------------------------------------------------------------------
# Isaac Lab -- one pipeline per registered task
# ---------------------------------------------------------------------------

def _isaac_task_pipeline(task: str, label: str, config_name: str) -> PipelineAdapter:
    isaac_root = SIM_ROOT / "isaac_lab"

    def _launch(_run_name: str, _timesteps: int, num_envs: int) -> list[str]:
        sh = _isaaclab_sh()
        script = isaac_root / "scripts" / "train.py"
        cmd = [str(sh), "-p", str(script), "--task", task]
        if num_envs:
            cmd += ["--num_envs", str(num_envs)]
        return cmd

    def _available() -> bool:
        return _isaaclab_sh() is not None

    def _view_scene(num_envs: int) -> list[str]:
        sh = _isaaclab_sh()
        script = isaac_root / "scripts" / "view_scene.py"
        cmd = [str(sh), "-p", str(script), "--task", task]
        if num_envs:
            cmd += ["--num_envs", str(num_envs)]
        return cmd

    return PipelineAdapter(
        id=f"isaac_{task}",
        label=f"Isaac Lab — {label}",
        runs_root=isaac_root / "runs" / task,
        config_yaml_path=isaac_root / "config" / config_name,
        manifest_kind="isaac_tfevents",
        tunable_params=[
            TunableParam(("total_timesteps",), "Total timesteps", "int", 10_000, 50_000_000, 10_000, 0, 2_000_000),
            TunableParam(("learning_rate",), "Learning rate", "float", 1e-6, 1.0, 1e-5, 6, 3e-4),
            TunableParam(("ent_coef",), "Entropy coefficient", "float", 0.0, 1.0, 1e-4, 5, 0.0),
            TunableParam(("n_steps",), "n_steps (per env)", "int", 8, 8192, 8, 0, 128),
            TunableParam(("batch_size",), "Batch size", "int", 8, 8192, 8, 0, 64),
            TunableParam(("policy_kwargs", "net_arch", "pi"), "Policy net layers", "int_list", default=[64, 64]),
            TunableParam(("policy_kwargs", "net_arch", "vf"), "Value net layers", "int_list", default=[64, 64]),
        ],
        # The one task config file also holds reward:/curriculum: blocks (ported verbatim from the
        # MuJoCo pipelines' env yaml, see isaac_lab/config/pick_place_env.yaml's header comment) --
        # same file, exposed a second way via the auto-form sections.
        env_config_yaml_path=isaac_root / "config" / config_name,
        launch_command=_launch,
        live_preview_env_factory=None,  # Isaac Sim's own GUI already shows every parallel robot.
        supports_run_name=False,  # train.py always writes to runs/<task> -- no per-run subdirs.
        supports_num_envs=True,
        available=_available,
        unavailable_reason=(
            "Isaac Sim / isaaclab.sh not found on this machine. Stats and config editing still "
            "work (they only read/write files in the repo) -- launching training or the live "
            "multi-robot viewer needs to run on a machine with Isaac Sim installed."
        ),
        view_scene_command=_view_scene,
    )


ISAAC_TASKS = [
    _isaac_task_pipeline("Isaac-PickPlace-Humanoid-v0", "Pick-Place", "pick_place_env.yaml"),
    _isaac_task_pipeline("Isaac-CameraPickPlace-Humanoid-v0", "Camera Pick-Place", "camera_rgbd_pick_place_env.yaml"),
    _isaac_task_pipeline("Isaac-BinSorter-Humanoid-v0", "Bin Sorter", "bin_sorter_env.yaml"),
    _isaac_task_pipeline("Isaac-TouchCube-Humanoid-v0", "Touch Cube", "touch_cube_env.yaml"),
]

PIPELINES: list[PipelineAdapter] = [CAMERA_PICK_PLACE, CAMERA_APPROACH_ONLY, PICK_PLACE, *ISAAC_TASKS]


def get_pipeline(pipeline_id: str) -> PipelineAdapter:
    for p in PIPELINES:
        if p.id == pipeline_id:
            return p
    raise KeyError(pipeline_id)
