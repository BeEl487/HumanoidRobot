"""Scene + task config for dual-arm bin picking. Port of config/env.yaml + config/scene.yaml."""

from __future__ import annotations

import pathlib

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaac_lab.assets.humanoid_robot import HUMANOID_TOP_HALF_CFG

CONFIG_YAML = pathlib.Path(__file__).resolve().parents[2] / "config" / "bin_sorter_env.yaml"


@configclass
class BinSorterSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9))
    )
    robot: ArticulationCfg = HUMANOID_TOP_HALF_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    bin_tray = AssetBaseCfg(
        prim_path="/World/envs/env_.*/Bin",
        spawn=sim_utils.CuboidCfg(
            size=(0.30, 0.20, 0.78),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.15, 0.0, 0.39)),
    )

    # object_0 -- the single fixed grasp target (bin_picking_env.py's own scope note: true
    # multi-object target selection is out of scope). Other object slots the MuJoCo scene defines
    # for domain randomization are omitted here; add more RigidObjectCfg entries + extend
    # bin_sorter_env.py's reset if multi-object clutter is needed later.
    object_0: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object0",
        spawn=sim_utils.CuboidCfg(
            size=(0.03, 0.03, 0.03),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.6, 0.1)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.0, 0.82)),
    )


@configclass
class BinSorterEnvCfg(DirectRLEnvCfg):
    decimation = 10
    episode_length_s = 10.0  # 200 steps @ 20 Hz -- matches episode_max_steps

    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=10)
    scene: BinSorterSceneCfg = BinSorterSceneCfg(num_envs=4096, env_spacing=2.5)

    # both arms active: 2 x (4 arm joints + 2 gripper finger joints) = 12, matching
    # JointIndex(active_arms=[left,right]).arm_joint_names + gripper_joint_names' combined length.
    action_space = 12
    # joint_pos(8) + joint_vel(8) + gripper_pos(2) + ee_pos(6) + object_pos(3) + object_present(1)
    observation_space = 28
    state_space = 0

    config_path: str = str(CONFIG_YAML)
