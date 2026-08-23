#!/usr/bin/env python3
"""Robot control script -- single entry point, runs on the Le Potato.

Owns the control loop: talks to the Teensy 4.1 (which drives the 8 ODrive
Minis over CAN, see docs/ARCHITECTURE.md §3-4), keeps a live RobotState, and
serves it to any connected viewer/controller app over TCP (robot/server.py).

Usage:
    python robot_control.py                 # simulated telemetry, no hardware needed
    python robot_control.py --serial-port /dev/ttyACM0   # real Teensy over USB

SSH in and run this on the Le Potato; run viewer/viewer_app.py on your own
machine pointed at the Le Potato's IP to watch stats live and send targets.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time

import config
from robot.camera import NullCamera
from robot.server import TelemetryServer
from robot.state import RobotState
from robot.teensy_link import SimulatedTeensyLink, TeensyLink, apply_telemetry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("robot_control")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial-port", default=None,
                         help=f"Teensy USB serial port. Omit to run simulated (default: {config.TEENSY_SERIAL_PORT} if --real-hardware passed)")
    parser.add_argument("--baud", type=int, default=config.TEENSY_SERIAL_BAUD)
    parser.add_argument("--real-hardware", action="store_true",
                         help="Use a real Teensy link instead of simulated telemetry")
    parser.add_argument("--host", default=config.SERVER_HOST)
    parser.add_argument("--port", type=int, default=config.SERVER_PORT)
    args = parser.parse_args()

    # The one shared object: link writes telemetry into it (from its reader
    # thread), server reads it out to broadcast (from client threads), and
    # the main loop below writes .target into it. No lock on this one --
    # every write replaces a single float/list wholesale, so worst case a
    # reader sees a slightly stale value for one tick, never a torn one.
    # pending_targets below is different (multi-step read-modify-clear) and
    # does need a lock, see below.
    state = RobotState(joint_names=config.JOINTS)
    camera = NullCamera()
    state.camera_available = camera.available

    # Targets queued by a viewer command, drained into the Teensy link on the
    # next control-loop tick below. Buffering (instead of sending straight
    # from on_command, which runs on the server's own thread) keeps all
    # writes to the Teensy on one thread. Guarded by a lock: on_command can
    # fire from any client thread at any time, including in the middle of
    # the control loop's copy-then-clear below -- without the lock a target
    # that lands in that gap gets silently dropped.
    pending_targets: dict[str, float] = {}
    pending_targets_lock = threading.Lock()

    # Callback the Teensy link fires (from its own reader thread) for every
    # telemetry line it receives.
    def on_telemetry(msg: dict) -> None:
        apply_telemetry(state, msg)

    # Callback the server fires (from a per-client thread) for every command
    # a viewer sends. Only queues the target -- never talks to the link
    # directly, since this runs on a different thread than the control loop.
    def on_command(msg: dict) -> None:
        if msg.get("cmd") == "set_targets":
            targets = msg.get("targets", {})
            with pending_targets_lock:
                for name, value in targets.items():
                    if name in config.JOINTS:
                        pending_targets[name] = float(value)
                    else:
                        log.warning("Ignoring target for unknown joint: %s", name)

    # Real hardware needs --real-hardware explicitly so the script never
    # tries to open a serial port (and fail) when you just wanted to test
    # the control loop / viewer wiring.
    if args.real_hardware:
        port = args.serial_port or config.TEENSY_SERIAL_PORT
        log.info("Connecting to Teensy on %s @ %d baud", port, args.baud)
        link = TeensyLink(port, args.baud, on_telemetry)
    else:
        log.info("No --real-hardware flag: running with SIMULATED telemetry")
        link = SimulatedTeensyLink(config.JOINTS, on_telemetry)

    server = TelemetryServer(
        args.host, args.port, get_state=lambda: state,
        on_command=on_command, broadcast_hz=config.TELEMETRY_BROADCAST_HZ,
    )

    link.start()    # spins up the Teensy reader thread (real or simulated)
    server.start()  # spins up the accept-loop + per-client threads
    log.info("Viewer/controller server listening on %s:%d", args.host, args.port)

    # Main thread does only this: at a fixed tick rate, flush any targets a
    # viewer queued via on_command out to the Teensy and mirror them into
    # state so the next telemetry broadcast shows the new target. All actual
    # I/O (serial reads, TCP reads/writes) happens on link's and server's own
    # threads, not here.
    period = 1.0 / config.CONTROL_LOOP_HZ
    try:
        while True:
            with pending_targets_lock:
                targets_to_send = dict(pending_targets)
                pending_targets.clear()
            if targets_to_send:
                link.send_targets(targets_to_send)
                for name, value in targets_to_send.items():
                    state.joints[name].target = value
            time.sleep(period)
    except KeyboardInterrupt:
        log.info("Shutting down")
    finally:
        server.stop()
        link.stop()
        camera.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
