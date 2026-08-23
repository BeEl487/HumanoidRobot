# Isaac Sim / Isaac Lab port

Port of the MuJoCo + Gymnasium + Stable-Baselines3 training stack in `simulation/sim_env` and
`simulation/training` onto Isaac Sim (PhysX) + Isaac Lab. This directory is new and additive --
the MuJoCo stack is untouched and still the one with real trained checkpoints
(`simulation/training/pick_place/runs`, `simulation/training/camera_pick_place/runs`).

## Why this isn't a drop-in

MuJoCo and Isaac Lab differ in ways that mean this is a re-implementation guided by the MuJoCo
envs' reward/curriculum logic, not a transpile:

- **Assets**: Isaac Lab loads USD, not MJCF/URDF. `assets/convert_urdf_to_usd.py` converts
  `simulation/models/urdf/humanoid.urdf` via Isaac Lab's `UrdfConverter`. The MJCF-only layer
  (suction weld equality constraint, gripper finger mimic joint, cameras, contact params) built by
  `simulation/scripts/build_model.py` has no URDF equivalent and is rebuilt in Isaac Lab's own
  terms per task (see each task's env file).
- **Suction weld**: MuJoCo modeled suction as a toggleable `eq_active` weld constraint. PhysX has
  no equality-constraint primitive; the Isaac Lab envs instead use a `FixedJoint` created/destroyed
  between the gripper frame and the object rigid body at attach/detach time (see
  `tasks/pick_place/pick_place_env.py::_attach_suction` / `_detach_suction`).
- **Parallelism**: Isaac Lab is GPU-batched (thousands of cloned envs in one PhysX scene) rather
  than CPU `SubprocVecEnv` workers. `num_envs` in each task cfg replaces `n_envs` in the SB3
  configs; there is no per-env Python process.
- **RL framework**: kept on Stable-Baselines3 (`MultiInputPolicy`, same PPO hyperparameters as the
  MuJoCo runs) via Isaac Lab's `isaaclab_rl.sb3` wrapper, specifically so the existing
  `config/train_pick_place_ppo.yaml` / `config/camera_rgbd_pick_place_train.yaml` tuning history
  (entropy-collapse fixes, curriculum annealing, etc.) transfers directly instead of being
  re-derived for rsl_rl/rl_games/skrl.
- **Camera**: the RGB-D task (`tasks/camera_pick_place`) uses Isaac Lab's `TiledCamera` (GPU tiled
  rendering across all envs at once) instead of MuJoCo's per-env `mujoco.Renderer`.

## Prerequisites

Not installed in this repo/environment -- install separately:

- Isaac Sim 4.5+ and Isaac Lab (`isaaclab`), per NVIDIA's install docs.
- A CUDA-capable GPU (PhysX GPU pipeline; the whole point of the batched-env speedup).
- `pip install stable-baselines3` inside the Isaac Lab Python environment.

Nothing under `isaac_lab/` can be run or tested in this repo/session -- no Isaac Sim install here.
Code follows Isaac Lab's documented APIs (as of the Isaac Lab 2.x / "isaaclab" package rename) but
has not been executed against a real Isaac Sim instance. Treat it as a structured starting point,
verify against whatever Isaac Lab version you install, and expect API drift to fix on first run.

## Layout

```
isaac_lab/
  assets/
    convert_urdf_to_usd.py   # one-time URDF -> USD conversion (run with Isaac Sim's python.sh)
    humanoid_robot.py        # ArticulationCfg for the converted robot
  tasks/
    pick_place/              # suction_pick_place_env.py port (state-based observation)
    camera_pick_place/       # + RGB-D TiledCamera observation, camera-occlusion reward term
    bin_sorter/               # bin_picking_env.py port (dual-arm parallel-jaw grasp)
  scripts/
    train.py                 # SB3 PPO training entrypoint (mirrors train_ppo_pick_place.py)
    play.py                  # load a checkpoint, run + optionally render episodes
  config/
    pick_place_env.yaml              # ported from simulation/config/pick_place_env.yaml
    camera_rgbd_pick_place_env.yaml  # ported from simulation/config/camera_rgbd_pick_place_train.yaml
    bin_sorter_env.yaml               # ported from simulation/config/env.yaml
```

## Task <-> source mapping

| Isaac Lab task | MuJoCo source |
|---|---|
| `tasks/pick_place` | `sim_env/suction_pick_place_env.py` + `sim_env/pick_place_rewards.py` + `config/pick_place_env.yaml` |
| `tasks/camera_pick_place` | above + `sim_env/rgbd_vision_wrapper.py` + `config/camera_rgbd_pick_place_train.yaml` |
| `tasks/bin_sorter` | `sim_env/bin_picking_env.py` + `sim_env/rewards.py` + `config/env.yaml` |

Reward constants (weights, thresholds, curriculum probabilities) were copied verbatim from the
MuJoCo configs into `config/*.yaml` here -- they encode a lot of hard-won tuning history (see the
inline comments in the original YAML files) that should carry over as the starting point, not be
re-derived from scratch on the new physics backend. Expect to re-tune regardless: PhysX contact/
friction behavior does not numerically match MuJoCo's, so absolute thresholds (e.g.
`max_attach_distance_m`, `stall_velocity_threshold_rad_s`) are likely to need adjustment even if
the reward *structure* (one-time milestone bonuses, no farmable continuous bonus -- see each
reward module's docstring) carries over unchanged.

## Running (once Isaac Lab is installed)

```bash
# 1. Convert the URDF once
./isaaclab.sh -p simulation/isaac_lab/assets/convert_urdf_to_usd.py

# 2. Train
./isaaclab.sh -p simulation/isaac_lab/scripts/train.py --task Isaac-PickPlace-Humanoid-v0 --num_envs 4096

# 3. Play back a checkpoint
./isaaclab.sh -p simulation/isaac_lab/scripts/play.py --task Isaac-PickPlace-Humanoid-v0 --checkpoint <path>
```
