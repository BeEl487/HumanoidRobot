"""In-memory snapshot of the robot's current state.

This is the one object the control loop, the Teensy link, and the viewer
server all read/write -- keeps them decoupled from each other.
"""

from dataclasses import dataclass, field
import time


@dataclass
class JointState:
    pos: float = 0.0
    vel: float = 0.0
    iq_current_a: float = 0.0
    # ODrive Mini v3.6 has no confirmed motor-temperature sensor readout yet
    # (see docs/ARCHITECTURE.md §3/§9) -- stays None until that's resolved.
    temp_c: float | None = None
    target: float = 0.0

    def to_dict(self) -> dict:
        return {
            "pos": self.pos,
            "vel": self.vel,
            "iq_current_a": self.iq_current_a,
            "temp_c": self.temp_c,
            "target": self.target,
        }


@dataclass
class RobotState:
    joint_names: list[str]
    joints: dict[str, JointState] = field(default_factory=dict)
    vbus_voltage: float = 0.0
    total_current_a: float = 0.0
    errors: list[str] = field(default_factory=list)
    teensy_connected: bool = False
    camera_available: bool = False
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self):
        for name in self.joint_names:
            self.joints.setdefault(name, JointState())

    def to_dict(self) -> dict:
        return {
            "type": "telemetry",
            "timestamp": self.timestamp,
            "teensy_connected": self.teensy_connected,
            "camera_available": self.camera_available,
            "vbus_voltage": self.vbus_voltage,
            "total_current_a": self.total_current_a,
            "errors": self.errors,
            "joints": {name: j.to_dict() for name, j in self.joints.items()},
        }
