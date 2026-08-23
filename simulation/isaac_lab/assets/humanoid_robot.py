"""ArticulationCfg for the converted humanoid top-half (torso + 2x 4-DOF arms + placeholder
parallel-jaw grippers). Joint names below mirror sim_env/robot_model.py's naming
(`{side}_{shoulder_yaw,shoulder_pitch,shoulder_roll,elbow}_joint`, `{side}_gripper_finger{1,2}_joint`)
so task code can reuse the same string patterns as the MuJoCo envs.

Joint limits/velocity caps are restated from models/urdf/humanoid.urdf rather than re-read at
runtime (UrdfConverter does carry URDF <limit> into the USD schema, so ImplicitActuatorCfg's
own effort/velocity_limit below are belt-and-suspenders bounds, not the source of truth).
"""

from __future__ import annotations

import pathlib

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
import isaaclab.sim as sim_utils

USD_PATH = str(pathlib.Path(__file__).resolve().parent / "usd" / "humanoid_top_half.usd")

ARM_JOINT_EXPR = "{side}_(shoulder_yaw|shoulder_pitch|shoulder_roll|elbow)_joint"
GRIPPER_JOINT_EXPR = "{side}_gripper_finger[12]_joint"

# From humanoid.urdf: shoulder_yaw/pitch/roll effort=3.0, elbow effort=2.0, all velocity=2.0944 rad/s.
HUMANOID_TOP_HALF_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Robot mounts overhead at world Z=0.92m (models/mjcf/scene.xml's "mount" body /
        # scripts/reachability_check.py's MOUNT_HEIGHT_M), not at the floor -- base_link/torso_link
        # carry no vertical offset of their own (see humanoid.urdf), so this pos IS the mount height.
        # Missing this put the robot's torso at world Z=0, entirely inside/below the table
        # (table top at 0.78m) and invisible in the viewport -- exactly what it looked like.
        pos=(0.0, 0.0, 0.92),
        joint_pos={
            "left_shoulder_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": -1.0472,
            "left_shoulder_roll_joint": 0.6981,
            "left_elbow_joint": 1.0472,
            "right_shoulder_yaw_joint": 0.0,
            "right_shoulder_pitch_joint": -1.0472,
            "right_shoulder_roll_joint": 0.6981,
            "right_elbow_joint": 1.0472,
            "left_gripper_finger1_joint": 0.015,
            "left_gripper_finger2_joint": 0.015,
            "right_gripper_finger1_joint": 0.015,
            "right_gripper_finger2_joint": 0.015,
        },
    ),
    actuators={
        "arms": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_(shoulder_yaw|shoulder_pitch|shoulder_roll)_joint"],
            effort_limit=3.0,
            velocity_limit=2.0944,
            stiffness=400.0,
            damping=40.0,
        ),
        "elbows": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_elbow_joint"],
            effort_limit=2.0,
            velocity_limit=2.0944,
            stiffness=400.0,
            damping=40.0,
        ),
        "grippers": ImplicitActuatorCfg(
            joint_names_expr=["(left|right)_gripper_finger[12]_joint"],
            effort_limit=10.0,
            velocity_limit=0.1,
            stiffness=1000.0,
            damping=50.0,
        ),
    },
)


def arm_joint_names(side: str) -> list[str]:
    return [f"{side}_shoulder_yaw_joint", f"{side}_shoulder_pitch_joint",
            f"{side}_shoulder_roll_joint", f"{side}_elbow_joint"]


def gripper_joint_names(side: str) -> list[str]:
    return [f"{side}_gripper_finger1_joint", f"{side}_gripper_finger2_joint"]


def ee_body_name(side: str) -> str:
    return f"{side}_gripper_base_link"
