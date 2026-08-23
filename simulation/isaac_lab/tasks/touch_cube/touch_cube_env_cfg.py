"""Scene + task config for the minimal touch-the-cube task -- see
isaac_lab/config/touch_cube_env.yaml for why this task exists (a fast, unambiguous pipeline
smoke-test rung below the full pick_place task) and all tunable values.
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

CONFIG_YAML = pathlib.Path(__file__).resolve().parents[2] / "config" / "touch_cube_env.yaml"


@configclass
class TouchCubeSceneCfg(InteractiveSceneCfg):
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

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.04, 0.04, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.16, 0.0, 0.82)),
    )


@configclass
class TouchCubeEnvCfg(DirectRLEnvCfg):
    decimation = 10
    episode_length_s = 7.5  # 150 steps @ 20 Hz -- matches episode_max_steps in the YAML

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=10, device="cuda:0")
    scene: TouchCubeSceneCfg = TouchCubeSceneCfg(num_envs=2048, env_spacing=2.5)

    # 4 arm joints only (shoulder_yaw, shoulder_pitch, shoulder_roll, elbow) -- no suction/gripper
    # action at all, since this task's only goal is reaching contact, not picking anything up.
    action_space = 4
    # joint_pos(4) + joint_vel(4) + ee_pos(3) + cube_pos(3)
    observation_space = 14
    state_space = 0

    config_path: str = str(CONFIG_YAML)
