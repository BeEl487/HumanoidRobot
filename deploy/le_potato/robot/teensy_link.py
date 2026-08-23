"""Teensy 4.1 <-> Le Potato link.

Protocol (resolves the open question in docs/ARCHITECTURE.md §4/§9): newline-
delimited JSON over USB-CDC serial. The Teensy is the "dumb relay" -- it
executes joint targets over CAN to the ODrives and reports back telemetry it
read off the CAN buses (heartbeat/encoder/Iq per docs/ARCHITECTURE.md §3),
one JSON object per line in each direction:

  Le Potato -> Teensy: {"cmd": "set_targets", "targets": {"<joint>": <rad>, ...}}
  Teensy -> Le Potato:  {"type": "telemetry", "vbus_v": <float>,
                         "joints": {"<joint>": {"pos":, "vel":, "iq_a":}, ...},
                         "errors": [...]}

The Teensy firmware doesn't implement this yet (still a receive-only CAN
listener, see firmware/teensy/src/main.cpp) -- SimulatedTeensyLink lets this
script be developed and the viewer app tested on the Le Potato before that
firmware work lands. Swap to TeensyLink once the firmware speaks this
protocol.
"""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Callable

from robot.state import RobotState


class TeensyLink:
    """Real serial link to the Teensy. Requires pyserial."""

    def __init__(self, port: str, baud: int, on_telemetry: Callable[[dict], None]):
        import serial  # local import: only required when actually using real hardware

        self._on_telemetry = on_telemetry
        self._ser = serial.Serial(port, baud, timeout=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._ser.close()

    def send_targets(self, targets: dict[str, float]) -> None:
        line = json.dumps({"cmd": "set_targets", "targets": targets}) + "\n"
        self._ser.write(line.encode("utf-8"))

    def _read_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._ser.readline()
            except Exception:
                time.sleep(0.5)
                continue
            if not raw:
                continue
            try:
                msg = json.loads(raw.decode("utf-8", errors="ignore"))
            except ValueError:
                continue
            if msg.get("type") == "telemetry":
                self._on_telemetry(msg)


class SimulatedTeensyLink:
    """Synthetic telemetry generator -- no serial port required.

    Lets the control script and viewer app run/be tested on the Le Potato
    (or any dev machine) before the real Teensy firmware speaks the wire
    protocol above.
    """

    def __init__(self, joint_names: list[str], on_telemetry: Callable[[dict], None]):
        self._joint_names = joint_names
        self._on_telemetry = on_telemetry
        self._targets = {name: 0.0 for name in joint_names}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def send_targets(self, targets: dict[str, float]) -> None:
        self._targets.update(targets)

    def _run_loop(self) -> None:
        t0 = time.time()
        while not self._stop.is_set():
            t = time.time() - t0
            joints = {}
            for i, name in enumerate(self._joint_names):
                target = self._targets.get(name, 0.0)
                joints[name] = {
                    "pos": target + 0.02 * math.sin(t + i),
                    "vel": 0.02 * math.cos(t + i),
                    "iq_a": 0.3 + 0.1 * abs(math.sin(t * 0.5 + i)),
                }
            msg = {
                "type": "telemetry",
                "vbus_v": 12.0 + 0.1 * math.sin(t * 0.2),
                "joints": joints,
                "errors": [],
            }
            self._on_telemetry(msg)
            time.sleep(0.05)


def apply_telemetry(state: RobotState, msg: dict) -> None:
    """Merge a telemetry JSON message (real or simulated) into RobotState."""
    state.teensy_connected = True
    state.vbus_voltage = msg.get("vbus_v", state.vbus_voltage)
    state.errors = msg.get("errors", [])
    for name, jmsg in msg.get("joints", {}).items():
        if name not in state.joints:
            continue
        j = state.joints[name]
        j.pos = jmsg.get("pos", j.pos)
        j.vel = jmsg.get("vel", j.vel)
        j.iq_current_a = jmsg.get("iq_a", j.iq_current_a)
        j.temp_c = jmsg.get("temp_c", j.temp_c)
    # Sum over all 8 joints' last-known current, not just whichever joints
    # this particular message happened to include -- real Teensy firmware
    # will likely trickle telemetry in per-motor across 3 CAN buses rather
    # than batching the whole robot into one message every tick.
    state.total_current_a = sum(j.iq_current_a for j in state.joints.values())
    state.timestamp = time.time()
