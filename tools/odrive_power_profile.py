"""Switch an ODrive between supply profiles, and SAVE it so it survives power cycles.

    py -3.13 tools/odrive_power_profile.py psu5a     # small bench PSU (5 A max, can't absorb regen)
    py -3.13 tools/odrive_power_profile.py restore   # back to the battery / high-power settings
    py -3.13 tools/odrive_power_profile.py show      # just print the current settings

psu5a, applied 2026-12-09 for a 5 A regulated bench supply:
  dc_max_positive_current 4.5 A   the ODrive errors out (motor off) before the PSU hits its 5 A limit
  dc_max_negative_current -0.3 A  a bench PSU can't absorb regen current, so even slight regen trips
                                  a safe error instead of pumping up the bus voltage
  dc_bus_overvoltage_trip_level = supply + 4 V  stops the motor if regen does push the bus up
  motor current_lim 15 A          at a stall 15 A costs ~27 W of copper loss = ~2.3 A from a 12 V PSU
The values before the switch are backed up to odrive_logs/power_backup_<serial>.json, and `restore`
puts exactly those back. REMEMBER TO RUN `restore` WHEN THE BATTERY / BIG SUPPLY IS BACK.
Stop the motor (IDLE) before running this: saving reboots the ODrive.
"""

import json
import os
import sys
import time

import odrive
from odrive.enums import AXIS_STATE_IDLE

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "odrive_logs")
PSU5A = {
    "config.dc_max_positive_current": 4.5,
    "config.dc_max_negative_current": -0.3,
    "config.dc_bus_overvoltage_trip_level": None,  # set at apply time to vbus + 4 V (12 V or 24 V PSU)
    "axis0.motor.config.current_lim": 15.0,
}


def get(o, path):
    obj = o
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def set_(o, path, value):
    *parents, leaf = path.split(".")
    obj = o
    for p in parents:
        obj = getattr(obj, p)
    setattr(obj, leaf, value)


def show(o):
    for k in PSU5A:
        print(f"  {k:40s} = {get(o, k)}")
    print(f"  vbus = {o.vbus_voltage:.2f} V")


def save(o):
    try:
        o.save_configuration()  # reboots the ODrive on 0.5.1
    except Exception:
        pass
    time.sleep(4)
    o2 = odrive.find_any(timeout=20)
    if o2 is None:
        raise SystemExit("Saved, but the ODrive didn't come back on USB - re-run `show` to check.")
    return o2


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "show"
    o = odrive.find_any(timeout=20)
    if o is None:
        raise SystemExit("No ODrive found (close the console / other scripts first).")
    serial = format(o.serial_number, "X")
    backup = os.path.join(LOG_DIR, f"power_backup_{serial}.json")
    if mode == "show":
        show(o)
        return
    if o.axis0.current_state != AXIS_STATE_IDLE:
        raise SystemExit("Motor is not IDLE - stop it first (saving reboots the ODrive).")
    if mode == "psu5a":
        if not os.path.exists(backup):  # never overwrite the original battery settings
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(backup, "w") as f:
                json.dump({k: get(o, k) for k in PSU5A}, f, indent=2)
            print(f"Backed up current settings to {backup}")
        for k, v in PSU5A.items():
            set_(o, k, round(o.vbus_voltage + 4.0, 1) if v is None else v)
        o = save(o)
        print("PSU 5 A profile applied and saved:")
        show(o)
        print("\n*** REMEMBER: run `py -3.13 tools/odrive_power_profile.py restore` when the battery is back. ***")
    elif mode == "restore":
        if not os.path.exists(backup):
            raise SystemExit(f"No backup at {backup} - nothing to restore.")
        with open(backup) as f:
            old = json.load(f)
        for k, v in old.items():
            set_(o, k, v)
        o = save(o)
        os.rename(backup, backup.replace(".json", f"_restored_{time.strftime('%Y%m%d-%H%M%S')}.json"))
        print("Battery / high-power settings restored and saved:")
        show(o)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
