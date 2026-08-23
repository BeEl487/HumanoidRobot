"""Environment preset library backing the Simulation tab: named copies of a pipeline's scene/
domain-randomization config (table/bin/object/lighting jitter ranges -- see e.g.
config/pick_place_scene.yaml), so you can build and switch between several environments instead of
hand-editing the one live file training reads.

"Activating" a preset overwrites the pipeline's actual `scene_config_path` (the fixed path
sim_env/suction_pick_place_env.py etc. read at reset time, see pipelines.py) -- the literal link to
training: the very next episode reset, launch, live-preview tick, or test rollout reads that file, no
new CLI plumbing needed. Presets themselves are never read by training directly; they're just saved
copies this module knows how to write onto the live path.
"""

from __future__ import annotations

from pathlib import Path

from ruamel.yaml import YAML

from pipelines import PipelineAdapter, SIM_ROOT

_yaml = YAML()
_yaml.preserve_quotes = True
_yaml.indent(mapping=2, sequence=4, offset=2)

ENV_ROOT = SIM_ROOT / "config" / "environments"
DEFAULT_PRESET = "default"


def _preset_dir(pipeline: PipelineAdapter) -> Path | None:
    if pipeline.scene_config_path is None:
        return None
    return ENV_ROOT / pipeline.scene_config_path.stem


def _preset_path(pipeline: PipelineAdapter, name: str) -> Path:
    return _preset_dir(pipeline) / f"{name}.yaml"


def preset_path(pipeline: PipelineAdapter, name: str) -> Path:
    return _preset_path(pipeline, name)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ensure_default(pipeline: PipelineAdapter) -> None:
    """Seed a 'default' preset from the pipeline's current live scene file, the first time its
    preset directory is touched, so existing behavior is preserved rather than starting empty."""
    directory = _preset_dir(pipeline)
    if directory is None:
        return
    directory.mkdir(parents=True, exist_ok=True)
    default_path = directory / f"{DEFAULT_PRESET}.yaml"
    if not default_path.is_file() and pipeline.scene_config_path.is_file():
        default_path.write_text(_read_text(pipeline.scene_config_path), encoding="utf-8")


def list_presets(pipeline: PipelineAdapter) -> list[str]:
    directory = _preset_dir(pipeline)
    if directory is None:
        return []
    ensure_default(pipeline)
    return sorted(p.stem for p in directory.glob("*.yaml"))


def load_preset(pipeline: PipelineAdapter, name: str) -> dict:
    path = _preset_path(pipeline, name)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as f:
        return _yaml.load(f) or {}


def save_preset(pipeline: PipelineAdapter, name: str, data: dict) -> None:
    directory = _preset_dir(pipeline)
    directory.mkdir(parents=True, exist_ok=True)
    with _preset_path(pipeline, name).open("w", encoding="utf-8") as f:
        _yaml.dump(data, f)


def duplicate_preset(pipeline: PipelineAdapter, src_name: str, new_name: str) -> None:
    src = _preset_path(pipeline, src_name)
    dst = _preset_path(pipeline, new_name)
    dst.write_text(_read_text(src), encoding="utf-8")


def delete_preset(pipeline: PipelineAdapter, name: str) -> None:
    path = _preset_path(pipeline, name)
    if path.is_file():
        path.unlink()


def activate_preset(pipeline: PipelineAdapter, name: str) -> None:
    src = _preset_path(pipeline, name)
    pipeline.scene_config_path.write_text(_read_text(src), encoding="utf-8")


def active_preset_name(pipeline: PipelineAdapter) -> str | None:
    if pipeline.scene_config_path is None or not pipeline.scene_config_path.is_file():
        return None
    live_text = _read_text(pipeline.scene_config_path)
    for name in list_presets(pipeline):
        if _read_text(_preset_path(pipeline, name)) == live_text:
            return name
    return None
