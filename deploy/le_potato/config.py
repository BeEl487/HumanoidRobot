"""Static config for the Le Potato robot control script.

Per docs/ARCHITECTURE.md, actual CAN node IDs and joint limits are still open
questions -- the values below are placeholders until hardware measurements
land (see the Open Questions checklist).
"""

# Joints on the real robot (per docs/ARCHITECTURE.md §2/§9). Order is
# arbitrary but stable -- used as the canonical joint name list everywhere.
JOINTS = [
    "gimbal_pitch",
    "gimbal_roll",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
]

# Teensy 4.1 <-> Le Potato link (USB serial, newline-delimited JSON frames).
TEENSY_SERIAL_PORT = "/dev/ttyACM0"
TEENSY_SERIAL_BAUD = 115200

# How often the main control loop ticks (reads telemetry, applies targets).
CONTROL_LOOP_HZ = 50

# Viewer/controller link (plain TCP, newline-delimited JSON). Bind to
# 0.0.0.0 so a viewer on another machine on the LAN (or through an SSH
# tunnel) can connect.
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8765
TELEMETRY_BROADCAST_HZ = 10
