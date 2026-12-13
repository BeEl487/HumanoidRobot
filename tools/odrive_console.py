"""ODrive command prompt that also logs current/voltage/errors to CSV in the background.

    py -3.13 tools/odrive_console.py          (or double-click tools/odrive_console.bat)

Only one program can connect to the ODrive over USB, so use this INSTEAD of odrivetool: it's the
same kind of prompt, but every session is also logged to odrive_logs/<serial>_<date-time>.csv
(see odrive_logger.py for the columns). Claude can read those files to analyse a test.

At the prompt you have `odrv0` and `ax` (= odrv0.axis0), the odrive enums, and:
    stop()        -> motor off (IDLE). Use this first if anything goes wrong.
    arm()         -> closed-loop control
    status()      -> one-line state / position / current / errors
    errors()      -> list errors;  errors(True) also clears them
    peak()        -> peak motor current so far this session
    mark("text")  -> put a note in the log, e.g. mark("added 2kg at 100mm")
    log           -> path of this session's log file
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import IPython
    import odrive
    from odrive.enums import *  # noqa: F401,F403
    from odrive.utils import dump_errors
except ModuleNotFoundError as e:
    raise SystemExit(f"{e}. Wrong Python: plain `python` here is 3.12 without odrive. "
                     f"Use `py -3.13 tools/odrive_console.py` or double-click tools/odrive_console.bat.")

from odrive_logger import Logger  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", default=None, help="ODrive serial number (default: first one found)")
    ap.add_argument("--rate", type=float, default=50.0, help="log rate, Hz (default 50)")
    args = ap.parse_args()

    print("Looking for ODrive over USB... (close odrivetool first - only one program can connect)")
    odrv0 = odrive.find_any(serial_number=args.serial, timeout=15)
    if odrv0 is None:  # odrive 0.5.1 returns None on timeout
        raise SystemExit("No ODrive found. Is odrivetool (or another console) still open? Is it powered "
                         "and on the libusb-win32 driver in Zadig?")
    ax = odrv0.axis0
    serial = format(odrv0.serial_number, "X")

    logger = Logger(odrv0, ax, serial, args.rate)
    logger.start()
    print(f"Connected: serial {serial}, vbus {odrv0.vbus_voltage:.2f} V, "
          f"current_lim {ax.motor.config.current_lim:g} A\nLogging to {logger.path}")

    def stop():
        ax.requested_state = AXIS_STATE_IDLE  # noqa: F405
        logger.mark("stop()")
        print("axis0 -> IDLE (motor off)")

    def arm():
        ax.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL  # noqa: F405
        logger.mark("arm()")
        print("axis0 -> CLOSED_LOOP_CONTROL")

    def status():
        cc = ax.motor.current_control
        print(f"state={ax.current_state}  pos={ax.encoder.pos_estimate:+.3f} turns  "
              f"vel={ax.encoder.vel_estimate:+.2f} t/s  Iq={cc.Iq_measured:+.2f} A (sp {cc.Iq_setpoint:+.2f})  "
              f"vbus={odrv0.vbus_voltage:.2f} V  err axis=0x{ax.error:X} motor=0x{ax.motor.error:X} "
              f"enc=0x{ax.encoder.error:X} ctrl=0x{ax.controller.error:X}")

    def errors(clear=False):
        dump_errors(odrv0, clear)

    def peak():
        print(f"peak |Iq| = {logger.peak_iq:.2f} A at t={logger.peak_t:.1f} s")

    def mark(note):
        logger.mark(str(note))
        print(f"logged: {note}")

    ns = dict(globals())
    ns.update(odrv0=odrv0, ax=ax, stop=stop, arm=arm, status=status, errors=errors, peak=peak,
              mark=mark, log=logger.path)
    print(__doc__[__doc__.index("At the prompt"):])
    IPython.start_ipython(argv=["--no-banner", "--no-confirm-exit"], user_ns=ns)


if __name__ == "__main__":
    main()
