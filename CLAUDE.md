# HumanoidRobot project instructions

## Training pipelines and the dashboard

There's a native desktop dashboard, Training Mission Control, at `simulation/dashboard/`
(`python simulation/dashboard/app.py`) for tuning hyperparameters, watching training live (multiple
robots, per-camera feeds), running single-checkpoint test rollouts, and browsing stats/tensorboard
metrics across every run of every pipeline.

**Any training pipeline work -- new or edited, MuJoCo or Isaac Lab -- must follow
`simulation/training/RUN_CONVENTION.md`.** That's what makes a run show up correctly in the
dashboard: a `manifest.json` with a `sim_engine` field, tensorboard logs inside the run dir, and (if
you want the run visible in Live Training View while it's actively training) a `live_status.json` +
`live/<camera>.jpg` written on the cadence that doc describes. Read it before writing or modifying a
training script.

To register an entirely new pipeline (not just a new run of an existing one) with the dashboard, add
one `PipelineAdapter` to `simulation/dashboard/pipelines.py` -- that's the extensibility point;
nothing else in the dashboard needs to change.
