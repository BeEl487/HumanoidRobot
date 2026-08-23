"""Scene + task config for the suction pick-place task. Port of
config/pick_place_env.yaml + config/pick_place_scene.yaml -- see isaac_lab/config/pick_place_env.yaml
for the ported numeric values (loaded at runtime by pick_place_env.py, not duplicated here as
dataclass fields, so the YAML stays the single source of truth for tunables the same way the
MuJoCo config did).
"""

from __future__ import annotations

import pathlib

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaac_lab.assets.humanoid_robot import HUMANOID_TOP_HALF_CFG

CONFIG_YAML = pathlib.Path(__file__).resolve().parents[2] / "config" / "pick_place_env.yaml"


@configclass
class PickPlaceSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9)),
    )

    robot: ArticulationCfg = HUMANOID_TOP_HALF_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    table = AssetBaseCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.9, 0.78),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.35, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.16, -0.07, 0.39)),
    )

    # Source/destination boxes are visual + collision walls only (open-top); geometry from
    # isaac_lab/config/pick_place_env.yaml's scene block, itself restated from
    # config/pick_place_scene.yaml. Modeled as four thin wall cuboids would be more faithful to the
    # MuJoCo box geometry, but a single low-friction "tray" cuboid with the RigidObject cube
    # spawned inside is a reasonable first pass -- refine if PhysX contact behavior at the box
    # walls turns out to matter for training (the MuJoCo task's own history shows wall clearance
    # was a real failure mode, see config/env.yaml's v8 note for the sibling bin-picking task).
    source_box = AssetBaseCfg(
        prim_path="/World/envs/env_.*/SourceBox",
        spawn=sim_utils.CuboidCfg(
            size=(0.20, 0.15, 0.02),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.6)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.16, 0.12, 0.79)),
    )

    dest_box = AssetBaseCfg(
        prim_path="/World/envs/env_.*/DestBox",
        spawn=sim_utils.CuboidCfg(
            size=(0.20, 0.15, 0.02),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 0.2)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.16, -0.26, 0.79)),
    )

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, 0.12, 0.82)),
    )


@configclass
class PickPlaceEnvCfg(DirectRLEnvCfg):
    decimation = 10
    episode_length_s = 30.0  # 600 steps @ 20 Hz control -- matches episode_max_steps in the YAML

    # device="cuda:0" (also SimulationCfg's own default) -- explicit here since it's what actually
    # turns on PhysX's GPU pipeline; SimulationCfg's own docstring: "GPU simulation ... enabled by
    # default, but can be disabled by setting device to cpu". A CPU device would silently fall back
    # to single-threaded PhysX, defeating the whole point of GPU-batching num_envs=4096 below.
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=10, device="cuda:0")
    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=4096, env_spacing=2.5)

    # 4 arm joints (shoulder_yaw, shoulder_pitch, shoulder_roll, elbow -- robot_model.py's
    # ARM_JOINT_SUFFIXES) + 1 suction on/off command, same action contract as
    # SuctionPickPlaceEnv.action_space.
    action_space = 5
    # joint_pos(4) + joint_vel(4) + ee_pos(3) + cube_pos(3) + dest_pos(2) + is_attached(1) +
    # suction_cmd(1) -- same fields as SuctionPickPlaceEnv._get_obs, flattened into one vector
    # (Isaac Lab's DirectRLEnv observation_space here is a flat Box; the SB3 wrapper can present
    # it as a Dict if pick_place_env.py builds a dict instead -- see _get_observations).
    observation_space = 18
    state_space = 0

    config_path: str = str(CONFIG_YAML)
