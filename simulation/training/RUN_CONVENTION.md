# Training run convention

Any training pipeline in this repo -- existing or new -- needs its run directories laid out this
way to show up correctly in Training Mission Control (`simulation/dashboard/`, run with
`python simulation/dashboard/app.py`). The dashboard only ever reads files a pipeline already
produces (or is instrumented to produce per this doc) -- it never assumes anything not written here.

A "run directory" is one `<pipeline_runs_root>/<run_name>/` (or, for Isaac Lab, `runs/<task>/` --
that stack doesn't support named runs today).

## 1. `manifest.json` (one per run dir)

Required top-level fields:

- `"sim_engine"`: `"mujoco"` | `"isaac_lab"` -- the folder-level identifier the dashboard uses to
  know which engine produced this run, instead of guessing from which pipeline it was discovered
  under.
- `"total_timesteps_target"`: int, the run's planned total timesteps (used for the progress bar).
- `"last_updated"`: ISO 8601 timestamp, updated every time the manifest is rewritten.
- `"checkpoints"`: list of objects, each at minimum `{"step": int}`. Add whatever else is useful
  (`"checkpoint"`, `"video"`, `"video_pov"` relative paths, `"mean_reward"`, `"success_rate"`, ...) --
  the dashboard renders whatever keys are present rather than a fixed list, so adding a new metric
  here is enough to make it show up, no dashboard change required.

Write it atomically (temp file + `Path.replace`) so a dashboard poll mid-write never sees a
truncated file -- see `simulation/training/progress_artifacts.py`'s `_write_json_atomic` for the
pattern already used by the mujoco pipelines.

## 2. Tensorboard logs

Write them inside the run dir (SB3's `tensorboard_log=str(run_dir)` or equivalent) -- e.g.
`run_dir/logs/<run_name>_N/` or `run_dir/PPO_N/`, either is fine. The dashboard discovers and plots
*every* scalar tag it finds there, not a fixed allow-list, so nothing needs to change on the logging
side to get a new metric onto the Overview tab -- just log it with SB3's own logger as usual.

## 3. `live_status.json` (only while a process is actively training)

```json
{
  "sim_engine": "mujoco",
  "step": 1234560,
  "updated": "2026-08-20T12:00:00+00:00",
  "episode_started": "2026-08-20T11:59:52+00:00",
  "cameras": ["external", "head_camera"],
  "note": ""
}
```

- `"cameras"`: the names of the JPEGs written per §4 below (empty list for a state-only task with no
  camera -- the dashboard then shows status text only).
- Refresh it every render tick (see §4). Missing, or `"updated"` older than ~30s, means "not
  currently training" to the dashboard.
- On training end, remove the file (or leave it and let it go stale) so the dashboard can tell
  "finished" from "hung."

Write atomically, same as `manifest.json`.

## 4. `live/<camera_name>.jpg` (one per name listed in `live_status.json["cameras"]`)

The **actual current rollout** -- rendered from the live in-memory policy being optimized right now,
not a reloaded checkpoint -- overwritten in place (atomic temp+rename) on the same cadence as
`live_status.json`. A small burned-in status overlay (step/stage/reward) is encouraged, matching the
convention `rgbd_automation.py`'s `_overlay()` already uses on checkpoint videos.

Whatever writes these must force a fresh episode reset at least every 10 seconds of wall clock,
independent of natural termination, so the view can never get stuck showing one stalled episode.
Isaac Lab's batched envs reset individual envs constantly on their own (many short parallel episodes)
so this is satisfied structurally there without extra code.

## Reference implementation

- MuJoCo / SB3: `simulation/training/live_status.py` (the atomic-write helpers) plus
  `simulation/training/camera_pick_place/rgbd_automation.py`'s `RGBDArtifactCallback` (the
  once-per-second render/reset loop, on top of the existing checkpoint/eval/video cadence).
- Isaac Lab: `simulation/isaac_lab/scripts/live_status_callback.py`.
