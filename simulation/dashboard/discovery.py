"""Reads on-disk run artifacts into one normalized shape, so the rest of the dashboard never
special-cases a pipeline. See simulation/training/RUN_CONVENTION.md for the on-disk contract this
reads: manifest.json (+ sim_engine), tensorboard logs anywhere under the run dir, and the
"actively training" live_status.json + live/<camera>.jpg pair.

Two manifest sources, matching the two `manifest_kind`s in pipelines.py:
  - "mujoco_manifest": run_dir/manifest.json, the schema RGBDArtifactCallback/generate_camera_
    dashboard.py already write and consume (checkpoints[] + total_timesteps_target + last_updated
    + sim_engine).
  - "isaac_tfevents": no manifest.json exists for this stack -- progress comes from
    checkpoints/*.zip (SB3 CheckpointCallback's ckpt_<step>_steps.zip naming) and tensorboard event
    files; sim_engine is known statically (every isaac_* pipeline is Isaac Lab) rather than read
    from a file.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pipelines import PipelineAdapter

_STALE_SECONDS = 15 * 60  # no manifest/checkpoint update in this long -> treat as stopped, not running
_LIVE_STALE_SECONDS = 30  # no live_status.json update in this long -> "not currently training"


@dataclass
class CheckpointPoint:
    step: int
    mean_reward: float | None = None
    success_rate: float | None = None
    checkpoint_path: Path | None = None
    video_path: Path | None = None
    video_pov_path: Path | None = None


@dataclass
class RunSummary:
    pipeline_id: str
    name: str
    run_dir: Path
    sim_engine: str
    status: str  # "running" | "done" | "stopped" | "unknown"
    latest_step: int
    total_steps: int
    updated: str
    checkpoints: list[CheckpointPoint] = field(default_factory=list)
    fps: float | None = None
    eta_seconds: float | None = None

    @property
    def progress_pct(self) -> float:
        if not self.total_steps:
            return 0.0
        return min(100.0, 100.0 * self.latest_step / self.total_steps)

    @property
    def latest_success_rate(self) -> float | None:
        for cp in reversed(self.checkpoints):
            if cp.success_rate is not None:
                return cp.success_rate
        return None

    @property
    def latest_mean_reward(self) -> float | None:
        for cp in reversed(self.checkpoints):
            if cp.mean_reward is not None:
                return cp.mean_reward
        return None

    @property
    def latest_checkpoint(self) -> CheckpointPoint | None:
        return self.checkpoints[-1] if self.checkpoints else None

    @property
    def best_reward_checkpoint(self) -> CheckpointPoint | None:
        scored = [cp for cp in self.checkpoints if cp.mean_reward is not None]
        return max(scored, key=lambda cp: cp.mean_reward) if scored else None

    @property
    def best_success_checkpoint(self) -> CheckpointPoint | None:
        scored = [cp for cp in self.checkpoints if cp.success_rate is not None]
        return max(scored, key=lambda cp: cp.success_rate) if scored else None

    @property
    def latest_video_path(self) -> Path | None:
        for cp in reversed(self.checkpoints):
            if cp.video_path and cp.video_path.is_file():
                return cp.video_path
            if cp.video_pov_path and cp.video_pov_path.is_file():
                return cp.video_pov_path
        return None


@dataclass
class LiveStatus:
    sim_engine: str
    step: int
    updated: str
    episode_started: str
    cameras: list[str]
    note: str

    @property
    def is_fresh(self) -> bool:
        try:
            from datetime import datetime
            ts = datetime.fromisoformat(self.updated)
            age = time.time() - ts.timestamp()
        except (ValueError, TypeError):
            return False
        return age < _LIVE_STALE_SECONDS


def read_live_status(run_dir: Path) -> LiveStatus | None:
    path = run_dir / "live_status.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return LiveStatus(
        sim_engine=data.get("sim_engine", ""),
        step=data.get("step", 0),
        updated=data.get("updated", ""),
        episode_started=data.get("episode_started", ""),
        cameras=data.get("cameras", []),
        note=data.get("note", ""),
    )


def live_frame_path(run_dir: Path, camera_name: str) -> Path | None:
    path = run_dir / "live" / f"{camera_name}.jpg"
    return path if path.is_file() else None


def _recent(mtime: float) -> bool:
    return (time.time() - mtime) < _STALE_SECONDS


def _status(latest_step: int, total_steps: int, mtime: float | None) -> str:
    if total_steps and latest_step >= total_steps:
        return "done"
    if mtime is None:
        return "unknown"
    return "running" if _recent(mtime) else "stopped"


def _latest_fps_eta(run_dir: Path) -> tuple[float | None, float | None]:
    """Last fps/eta_seconds row self_monitor.MetricsLogger wrote to metrics_log.csv (logged every
    log_freq steps -- see RGBDArtifactCallback._on_step) -- cheap enough to re-read on every poll
    at this project's row counts (a few hundred to ~thousand rows over a 2M-step run)."""
    csv_path = run_dir / "metrics_log.csv"
    if not csv_path.is_file():
        return None, None
    import csv as _csv
    try:
        with open(csv_path, encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
    except OSError:
        return None, None
    for row in reversed(rows):
        try:
            fps = float(row["fps"]) if row.get("fps") not in (None, "") else None
            eta = float(row["eta_seconds"]) if row.get("eta_seconds") not in (None, "") else None
        except (ValueError, KeyError):
            continue
        if fps is not None or eta is not None:
            return fps, eta
    return None, None


def _latest_live_step(run_dir: Path) -> int | None:
    """Last global_step row self_monitor.MetricsLogger wrote to metrics_log.csv (logged every
    log_freq steps, e.g. 5000 -- far more frequent than manifest.json's checkpoints, which only
    get a new entry every eval_freq steps, e.g. 200000). Used so the Step/Progress columns update
    on this tighter cadence instead of jumping in eval_freq-sized chunks."""
    csv_path = run_dir / "metrics_log.csv"
    if not csv_path.is_file():
        return None
    import csv as _csv
    try:
        with open(csv_path, encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
    except OSError:
        return None
    for row in reversed(rows):
        try:
            return int(float(row["global_step"]))
        except (ValueError, KeyError):
            continue
    return None


def _discover_mujoco_manifest(pipeline: PipelineAdapter) -> list[RunSummary]:
    runs_root = pipeline.runs_root
    runs: list[RunSummary] = []
    if not runs_root.is_dir():
        return runs
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue  # mid-write -- next poll picks it up
        checkpoints = [
            CheckpointPoint(
                step=entry["step"],
                mean_reward=entry.get("mean_reward"),
                success_rate=entry.get("success_rate"),
                checkpoint_path=(run_dir / entry["checkpoint"]) if entry.get("checkpoint") else None,
                video_path=(run_dir / entry["video"]) if entry.get("video") else None,
                video_pov_path=(run_dir / entry["video_pov"]) if entry.get("video_pov") else None,
            )
            for entry in sorted(data.get("checkpoints", []), key=lambda e: e["step"])
        ]
        total_steps = data.get("total_timesteps_target", 0)
        latest_step = checkpoints[-1].step if checkpoints else 0
        try:
            mtime = manifest_path.stat().st_mtime
        except OSError:
            mtime = None
        status = _status(latest_step, total_steps, mtime)
        fps, eta_seconds = _latest_fps_eta(run_dir) if status == "running" else (None, None)
        if status == "running":
            # metrics_log.csv updates every log_freq steps (e.g. 5000), manifest.json's checkpoint
            # list only every eval_freq steps (e.g. 200000) -- prefer whichever is further along so
            # Step/Progress move on the tighter cadence instead of only jumping at eval_freq.
            live_step = _latest_live_step(run_dir)
            if live_step is not None and live_step > latest_step:
                latest_step = live_step
        runs.append(RunSummary(
            pipeline_id=pipeline.id,
            name=run_dir.name,
            run_dir=run_dir,
            # Older manifests predate the sim_engine field (RUN_CONVENTION.md) -- every pipeline
            # using this manifest kind is mujoco, so default rather than treat them as unknown.
            sim_engine=data.get("sim_engine", "mujoco"),
            status=status,
            latest_step=latest_step,
            total_steps=total_steps,
            updated=data.get("last_updated", ""),
            checkpoints=checkpoints,
            fps=fps,
            eta_seconds=eta_seconds,
        ))
    runs.sort(key=lambda r: r.updated, reverse=True)
    return runs


_CKPT_STEP_RE = re.compile(r"(\d+)")


def _parse_step(stem: str) -> int | None:
    match = _CKPT_STEP_RE.search(stem)
    return int(match.group(1)) if match else None


def _newest_event_dir(run_dir: Path) -> Path | None:
    """The most recently modified directory anywhere under run_dir containing tfevents files --
    covers both `logs/<run_name>_N/` (mujoco) and `PPO_N/` (Isaac Lab) without hardcoding either
    naming convention. SB3 writes a new numbered subdir per model.learn() call, so "newest" is the
    one still training (or the last one that ran)."""
    event_dirs = {f.parent for f in run_dir.rglob("events.out.tfevents.*")}
    if not event_dirs:
        return None
    return max(event_dirs, key=lambda d: d.stat().st_mtime)


def read_all_scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """Every scalar tag tensorboard has for this run's current/most-recent logger dir -- "every
    metric tensorboard shows", not a fixed allow-list, per RUN_CONVENTION.md #2."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return {}
    newest = _newest_event_dir(run_dir)
    if newest is None:
        return {}
    try:
        acc = EventAccumulator(str(newest), size_guidance={"scalars": 0})
        acc.Reload()
        return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags().get("scalars", [])}
    except Exception:
        return {}


def _discover_isaac_tfevents(pipeline: PipelineAdapter) -> list[RunSummary]:
    run_dir = pipeline.runs_root
    if not run_dir.is_dir():
        return []

    checkpoints_dir = run_dir / "checkpoints"
    ckpt_files = sorted(checkpoints_dir.glob("*.zip")) if checkpoints_dir.is_dir() else []
    scalars = read_all_scalars(run_dir)
    reward_curve = scalars.get("rollout/ep_rew_mean", [])

    checkpoints = []
    for f in ckpt_files:
        step = _parse_step(f.stem)
        if step is None:
            continue
        nearest_reward = min(reward_curve, key=lambda p: abs(p[0] - step))[1] if reward_curve else None
        checkpoints.append(CheckpointPoint(step=step, mean_reward=nearest_reward, checkpoint_path=f))
    checkpoints.sort(key=lambda c: c.step)

    total_steps = 0
    try:
        cfg = yaml.safe_load(pipeline.config_yaml_path.read_text(encoding="utf-8"))
        total_steps = int(cfg.get("total_timesteps", 0))
    except (OSError, yaml.YAMLError):
        pass

    latest_step = checkpoints[-1].step if checkpoints else (reward_curve[-1][0] if reward_curve else 0)
    mtime = None
    for f in ckpt_files:
        try:
            m = f.stat().st_mtime
            mtime = m if mtime is None else max(mtime, m)
        except OSError:
            pass
    updated = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(mtime)) if mtime else ""

    return [RunSummary(
        pipeline_id=pipeline.id,
        name=run_dir.name,
        run_dir=run_dir,
        sim_engine="isaac_lab",
        status=_status(latest_step, total_steps, mtime),
        latest_step=latest_step,
        total_steps=total_steps,
        updated=updated,
        checkpoints=checkpoints,
    )]


def discover_runs(pipeline: PipelineAdapter) -> list[RunSummary]:
    if pipeline.manifest_kind == "mujoco_manifest":
        return _discover_mujoco_manifest(pipeline)
    return _discover_isaac_tfevents(pipeline)
