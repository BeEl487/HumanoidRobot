"""One-time conversion of models/urdf/humanoid.urdf to USD for Isaac Sim.

Run with Isaac Lab's own Python (has the isaaclab.sim.converters module):

    ./isaaclab.sh -p simulation/isaac_lab/assets/convert_urdf_to_usd.py

Output: simulation/isaac_lab/assets/usd/humanoid_top_half.usd

The source URDF (per its own header comment) intentionally carries only kinematics/collision
geometry -- no actuators, gripper finger-mimic constraint, cameras, or suction weld, all of which
were added by simulation/scripts/build_model.py at the MJCF layer. UrdfConverter reproduces the
kinematics/collision side faithfully (fixed_base, self_collision, joint drive gains below); the
MuJoCo-only additions are rebuilt directly in Isaac Lab terms per task:
  - gripper finger mimic (finger2 mirrors finger1): task env applies the mirrored target directly
    to both joints each step rather than declaring a constraint (see pick_place_env.py).
  - suction weld: FixedJoint created/destroyed at runtime (see pick_place_env.py::_attach_suction).
  - cameras: added to the USD stage in each task's scene cfg (see camera_pick_place_env_cfg.py).
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import xml.etree.ElementTree as ET

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# isaaclab.sim (and every other isaaclab module that touches omni.* Kit extensions, e.g.
# omni.client) only becomes importable once the Kit app is actually running -- must launch before
# the import below, same requirement as scripts/train.py and scripts/play.py.
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
URDF_PATH = REPO_ROOT / "simulation" / "models" / "urdf" / "humanoid.urdf"
USD_OUT_DIR = pathlib.Path(__file__).resolve().parent / "usd"
USD_OUT_NAME = "humanoid_top_half.usd"
# Derived URDF (visual geometry added), generated fresh from URDF_PATH on every run -- Isaac
# Sim-only, never committed as a source file itself.
VISUAL_URDF_PATH = pathlib.Path(__file__).resolve().parent / "_generated_visual_humanoid.urdf"


def _make_visual_urdf(src_path: pathlib.Path, dst_path: pathlib.Path) -> None:
    """humanoid.urdf deliberately has <collision> geometry only, no <visual> (its own header
    comment: "collision geometry doubles as what MuJoCo renders" -- MuJoCo has no strict visual/
    collision split). Isaac Sim's URDF importer does NOT do the same doubling: a collision-only
    link produces zero renderable USD geometry, which is exactly why the robot was invisible in
    the viewport despite physics/PhysX working correctly (confirmed via a direct USD Gprim count
    on the converted asset -- 0 Gprims).

    Fix is isolated to this generated copy, not humanoid.urdf itself: build_model.py's MuJoCo
    pipeline assigns density per NAMED collision geom (GEOM_DENSITIES) and MuJoCo gives every geom
    mass by default regardless of visual/collision role -- adding <visual> siblings to the shared
    URDF would silently double every body's mass/inertia for the already-tuned, actively-used
    MuJoCo RL training pipeline. URDF's own <visual> tag has no physics/mass implications at all
    (unlike MuJoCo geoms), so duplicating collision geometry as <visual> here, in a copy only
    Isaac Lab's own conversion ever reads, is fully inert to that pipeline.
    """
    tree = ET.parse(src_path)
    root = tree.getroot()
    for link in root.findall("link"):
        for collision in list(link.findall("collision")):
            visual = ET.SubElement(link, "visual")
            origin = collision.find("origin")
            if origin is not None:
                visual.append(copy.deepcopy(origin))
            geometry = collision.find("geometry")
            if geometry is not None:
                visual.append(copy.deepcopy(geometry))
            material = ET.SubElement(visual, "material", {"name": "default_gray"})
            ET.SubElement(material, "color", {"rgba": "0.65 0.65 0.68 1.0"})
    tree.write(dst_path, xml_declaration=True, encoding="utf-8")


def main() -> None:
    USD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    _make_visual_urdf(URDF_PATH, VISUAL_URDF_PATH)
    cfg = UrdfConverterCfg(
        asset_path=str(VISUAL_URDF_PATH),
        usd_dir=str(USD_OUT_DIR),
        usd_file_name=USD_OUT_NAME,
        fix_base=True,  # torso is a rigid, non-actuated mount -- humanoid.urdf's own scope note (M1)
        merge_fixed_joints=False,  # keep ee_mount/gripper_base fixed joints as named frames
        self_collision=False,  # arms don't self-intersect in the URDF's joint ranges (per ASSUMPTIONS.md)
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=400.0, damping=40.0),
        ),
        # Per-joint drive overrides could go here (gains.stiffness/damping accept a dict keyed by
        # joint name instead of a single float) -- left at one flat value as a starting point; tune
        # against real training behavior since PhysX's implicit PD drive does not numerically match
        # MuJoCo's position actuators.
    )
    converter = UrdfConverter(cfg)
    print(f"Converted {URDF_PATH} -> {converter.usd_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
