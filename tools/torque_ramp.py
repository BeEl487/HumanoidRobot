"""Stepped stall-torque ramp against a fixed stop (the wooden board), with safety interlocks.

YOU run this, standing clear of the arm. It:
  1. takes the arm's current position as HOME (arm must be resting at home, not touching anything),
  2. creeps the arm to HOME-3 motor turns at low current until it presses on the board,
  3. pushes into the board at each current step (default 3..20 A) for 2 s, easing to 1.5 A between
     steps, logging everything to odrive_logs/ with a note at every step,
  4. goes back to IDLE (motor off) at the end, on any problem, on Ctrl+C, or if this script dies.

EMERGENCY STOP, fastest first:
  - press ANY KEY in this window (or Ctrl+C)            -> motor off within ~0.05 s
  - double-click tools/STOP.bat (works from any window)  -> motor off within ~0.05 s
  - pull the ODrive USB cable / close this window       -> ODrive watchdog cuts motor in 0.5 s
  - pull the battery lead                                -> everything off

Positions are MOTOR turns (25 motor turns = 1 output turn; 3 motor turns = 43 deg at the output).

Safety interlocks (any one -> motor off immediately):
  - travel window: position must stay between HOME-3.0 and HOME+0.5 turns (board slipped / arm
    moving toward the other stuff behind it),
  - slip: during a push, position moving more than 0.6 turns from where contact was made,
  - speed: motor faster than 2 turns/s while pushing (plus ODrive overspeed error at 4.8 turns/s),
  - ODrive watchdog 0.5 s: if this script crashes, USB drops or the PC freezes, the ODrive cuts
    the motor itself,
  - any ODrive error, bus voltage < 10.5 V,
  - ODrive heat: FET temperature checked every ~10 ms, abort above 70 C or 25 C above the start
    temperature; before every step the script holds a gentle push until the FET is back within
    8 C of the start and the winding model is under +20 C (gives up after 120 s),
  - winding temperature, two independent estimates (the motor has no temperature sensor):
      a) thermal model: copper loss 1.5*R*I^2 into a deliberately pessimistic first-order model
         (3 C/W, 60 J/C) -> abort if predicted rise > 50 C,
      b) measured: at stall, winding resistance = Vq / Iq from the ODrive's current controller;
         copper resistance rises 0.393 %/C, so R vs. its cold baseline gives the real temperature
         rise -> abort if > 50 C.
  Nothing is saved to the ODrive; all settings are restored at the end.

    py -3.13 tools/torque_ramp.py --dry-run          (connect + check + print plan, motor never on)
    py -3.13 tools/torque_ramp.py                    (real run, asks you to confirm first)
    py -3.13 tools/torque_ramp.py --steps 3 5 8 10 --hold 2
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import odrive  # noqa: E402
from odrive.enums import (AXIS_STATE_CLOSED_LOOP_CONTROL, AXIS_STATE_IDLE,  # noqa: E402
                          CONTROL_MODE_POSITION_CONTROL, CONTROL_MODE_TORQUE_CONTROL,
                          INPUT_MODE_TORQUE_RAMP, INPUT_MODE_TRAP_TRAJ)
from odrive_logger import Logger  # noqa: E402

KT = 0.087            # N.m/A, CubeMars RO80 KV105 spec (in-situ back-EMF test gave 0.084-0.086)
GEAR = 25
CONTACT_TURNS = -3.0  # aim point: board is at or before ~3 motor turns below home
CONTACT_MIN = -1.5    # a stall closer to home than this = hit something else, abort (board measured at -2.05)
START_MIN = -2.0      # arm must start closer to home than this (board measured at -2.09)
WINDOW = (-3.0, 0.5)  # allowed travel relative to home (user: past -3 the arm hits other stuff)
SLIP_TURNS = 0.6      # ~9 deg output. Measured flex is progressive: 0.08 @3A, 0.14 @8A, 0.26 @12A, 0.31 @~13A
MAX_VEL = 2.0         # motor turns/s
APPROACH_CURRENT = 4.0   # capped to the largest step at run time (scale protection)
REST_CURRENT = 1.5
PROBE_CURRENT = 5.0    # fixed current for the winding-resistance (temperature) reading
TORQUE_RAMP_A_S = 50.0  # torque ramps at 50 A/s instead of stepping (0.4 s to 20 A)
VBUS_MIN = 10.5
# ODrive heat (checked every ~10 ms): abort above FET_MAX absolute or FET_RISE_MAX above the start
# temperature; before each step, wait (pressing gently) until the FET is within FET_COOL of where it
# started and the winding model is under COOL_RISE.
FET_MAX, FET_RISE_MAX, FET_COOL = 70.0, 25.0, 8.0
RTH, CTH, MAX_RISE = 3.0, 60.0, 50.0  # pessimistic thermal model; abort limit (C rise)
COOL_RISE, COOL_MAX_S = 20.0, 120.0   # winding model must be under +20 C before the next step
CU_ALPHA = 0.00393
WATCHDOG_S = 0.5
STOP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")  # created by STOP.bat

try:
    import msvcrt  # Windows: any key in this window = stop
except ImportError:
    msvcrt = None


class Abort(Exception):
    pass


class Rig:
    def __init__(self, odrv, logger, home, r_cfg):
        self.o, self.a, self.log = odrv, odrv.axis0, logger
        self.home, self.r_cfg = home, r_cfg
        self.rise_model = 0.0
        self.r_cold = None
        self.t_last = time.perf_counter()
        self.contact = None
        self.pushing = False
        self.fast_count = 0
        self.fet_start = self.fet_peak = self.a.fet_thermistor.temperature

    def cool_down(self, rise_meas=float("nan")):
        """Before a step: hold the gentle rest push until the ODrive FET and the winding have cooled."""
        t0 = time.perf_counter()
        while True:
            fet = self.a.fet_thermistor.temperature
            hot_fet = fet > self.fet_start + FET_COOL
            hot_wind = self.rise_model > COOL_RISE or (rise_meas == rise_meas and rise_meas > COOL_RISE)
            if not (hot_fet or hot_wind):
                return
            waited = time.perf_counter() - t0
            if waited > COOL_MAX_S:
                raise Abort(f"still hot after {COOL_MAX_S:.0f} s cooling (FET {fet:.0f} C, winding model +{self.rise_model:.0f} C)")
            if waited == 0 or int(waited) % 5 == 0:
                print(f"   cooling: ODrive FET {fet:.0f} C (start {self.fet_start:.0f}), winding model +{self.rise_model:.0f} C ...",
                      end="\r")
            self.wait(0.5)
            rise_meas = float("nan")  # measured value is stale once we've rested; rely on the model

    def rel(self):
        return self.a.encoder.pos_estimate - self.home

    def check(self, iq_cmd=0.0):
        """Feed watchdog, run every interlock, update the thermal model. Returns (rel_pos, vel, iq)."""
        if msvcrt is not None and msvcrt.kbhit():
            msvcrt.getch()
            raise Abort("STOP: key pressed")
        if os.path.exists(STOP_FILE):
            raise Abort("STOP: stop button (STOP.bat)")
        a = self.a
        a.watchdog_feed()
        now = time.perf_counter()
        dt, self.t_last = now - self.t_last, now
        rel, vel = self.rel(), a.encoder.vel_estimate
        iq = a.motor.current_control.Iq_measured
        # thermal model: dT/dt = (P - T/Rth) / Cth
        p = 1.5 * self.r_cfg * iq * iq
        self.rise_model += dt * (p - self.rise_model / RTH) / CTH
        errs = (a.error, a.motor.error, a.encoder.error, a.controller.error)
        if any(errs):
            raise Abort(f"ODrive error axis=0x{errs[0]:X} motor=0x{errs[1]:X} enc=0x{errs[2]:X} ctrl=0x{errs[3]:X}")
        if a.current_state != AXIS_STATE_CLOSED_LOOP_CONTROL:
            raise Abort(f"axis left closed loop (state {a.current_state})")
        if not (WINDOW[0] <= rel <= WINDOW[1]):
            raise Abort(f"position {rel:+.2f} turns from home is outside the safe window {WINDOW}")
        # speed: must persist for 3 checks (~50 ms) - a single-sample spike is backlash take-up, not a slip
        # only motion INTO the board counts (negative); fast motion away = the flex springing back when
        # torque drops, which is harmless and stays inside the travel window
        self.fast_count = self.fast_count + 1 if (self.pushing and vel < -MAX_VEL) else 0
        if self.fast_count >= 3:
            raise Abort(f"moving at {vel:+.2f} turns/s while pushing - board slipped or something gave")
        if self.pushing and self.contact is not None and abs(rel - self.contact) > SLIP_TURNS:
            raise Abort(f"slipped {rel - self.contact:+.3f} turns from the contact point")
        if self.o.vbus_voltage < VBUS_MIN:
            raise Abort(f"bus voltage {self.o.vbus_voltage:.2f} V < {VBUS_MIN} V")
        fet = a.fet_thermistor.temperature
        self.fet_peak = max(self.fet_peak, fet)
        if fet > FET_MAX:
            raise Abort(f"ODrive FET temperature {fet:.0f} C > {FET_MAX:.0f} C")
        if fet > self.fet_start + FET_RISE_MAX:
            raise Abort(f"ODrive FET rose {fet - self.fet_start:.0f} C (> {FET_RISE_MAX:.0f} C) since the start")
        if self.rise_model > MAX_RISE:
            raise Abort(f"thermal model predicts +{self.rise_model:.0f} C in the winding")
        return rel, vel, iq

    def wait(self, seconds, iq_cmd=0.0):
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.check(iq_cmd)
            time.sleep(0.01)

    def resistance(self, seconds=0.4):
        """Winding resistance at stall = Vq / Iq, averaged. Only valid while pushing and not moving."""
        cc = self.a.motor.current_control
        vq, iq = [], []
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            self.check()
            vq.append(cc.v_current_control_integral_q)
            iq.append(cc.Iq_measured)
            time.sleep(0.01)
        i = sum(iq) / len(iq)
        return (sum(vq) / len(vq)) / i if abs(i) > 1 else float("nan")

    def torque(self, amps):
        """Push into the board (negative direction) with `amps` of motor current."""
        self.a.controller.input_torque = -abs(amps) * KT


def main():
    global CONTACT_MIN, CONTACT_TURNS, WINDOW, START_MIN, REST_CURRENT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, nargs="+", default=[3, 5, 8, 10, 12, 15, 18, 20], help="current steps, A")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds at each step (default 2)")
    ap.add_argument("--rest", type=float, default=3.0, help="seconds at 1.5 A between steps (default 3)")
    ap.add_argument("--arm-mm", type=float, default=150.0, help="lever arm for the kg readout (default 150)")
    ap.add_argument("--home", type=float, default=None,
                    help="absolute HOME position in motor turns (default: wherever the arm is now). The encoder "
                         "count resets at power-up, so re-check HOME after every power cycle.")
    ap.add_argument("--contact-min", type=float, default=None,
                    help=f"a stall closer to home than this (turns) is NOT the stop -> abort (default {CONTACT_MIN})")
    ap.add_argument("--aim", type=float, default=None,
                    help=f"approach target relative to home, past the stop (default {CONTACT_TURNS})")
    ap.add_argument("--window-low", type=float, default=None,
                    help=f"hard travel limit relative to home (default {WINDOW[0]})")
    ap.add_argument("--rest-current", type=float, default=None,
                    help=f"current between steps (default {REST_CURRENT}); keep it below the smallest step so every step loads in the same direction")
    ap.add_argument("--approach-current", type=float, default=APPROACH_CURRENT,
                    help=f"current used to drive onto the scale (default {APPROACH_CURRENT}, capped to the largest step). "
                         "Keep it at/below the first step: friction locks in whatever load the approach leaves behind")
    ap.add_argument("--sweep", action="store_true",
                    help="hysteresis sweep: go straight from step to step (no rest, no 5 A probe pulse) so the load "
                         "only ever rises on the way up and only ever falls on the way down; R is read at the step current")
    ap.add_argument("--dry-run", action="store_true", help="connect, check and print the plan; never turn the motor on")
    args = ap.parse_args()
    if args.contact_min is not None:
        CONTACT_MIN = args.contact_min
        START_MIN = min(START_MIN, CONTACT_MIN)
    if args.rest_current is not None:
        REST_CURRENT = args.rest_current
    if args.aim is not None:
        CONTACT_TURNS = args.aim
    if args.window_low is not None:
        WINDOW = (args.window_low, WINDOW[1])
    if not (WINDOW[0] < CONTACT_TURNS - 0.2 < CONTACT_MIN):
        raise SystemExit(f"need window-low < aim-0.2 < contact-min, got {WINDOW[0]}, {CONTACT_TURNS}, {CONTACT_MIN}")

    o = odrive.find_any(timeout=20)
    if o is None:
        raise SystemExit("No ODrive found - close odrive_console / odrivetool first.")
    a, c, m = o.axis0, o.axis0.controller, o.axis0.motor
    rng = m.config.requested_current_range
    if max(args.steps) > rng:
        raise SystemExit(f"Max step {max(args.steps)} A > ODrive requested_current_range {rng} A. "
                         "Raising that needs a config change + reboot - ask first.")
    if a.current_state not in (AXIS_STATE_IDLE, AXIS_STATE_CLOSED_LOOP_CONTROL):
        raise SystemExit(f"Axis is in state {a.current_state}, expected IDLE or closed loop. Type stop() in the console and retry.")
    if any((a.error, m.error, a.encoder.error, c.error)):
        raise SystemExit("ODrive has errors - clear them first (errors(True) in the console).")
    if not a.encoder.is_ready:
        raise SystemExit("Encoder not ready.")

    pos_now = a.encoder.pos_estimate
    home = pos_now if args.home is None else args.home
    if not (START_MIN < pos_now - home <= WINDOW[1]):
        raise SystemExit(f"Arm is at {pos_now - home:+.2f} turns from HOME ({home:.3f}); it must start between "
                         f"{START_MIN:+.1f} and {WINDOW[1]:+.1f} (i.e. off the board, not past home).")
    out_deg = lambda turns: turns / GEAR * 360  # noqa: E731
    print(f"\nODrive {o.serial_number:X}: vbus {o.vbus_voltage:.2f} V, FET {a.fet_thermistor.temperature:.0f} C, "
          f"R {m.config.phase_resistance*1000:.0f} mOhm")
    print(f"HOME = {home:.3f} turns (arm now at {pos_now - home:+.2f}). Board expected between HOME{CONTACT_MIN:+.1f} and HOME{CONTACT_TURNS:+.1f} turns "
          f"({out_deg(CONTACT_TURNS):+.0f} deg at the output).")
    print(f"Safe window HOME{WINDOW[0]:+.1f} .. HOME{WINDOW[1]:+.1f} turns "
          f"({out_deg(WINDOW[0]):+.0f} .. {out_deg(WINDOW[1]):+.0f} deg output).")
    peak_w = 1.5 * m.config.phase_resistance * max(args.steps) ** 2
    print(f"Steps (A): {args.steps}, {args.hold:g} s each, " + ("SWEEP (no rest, no probe). " if args.sweep else
          f"{args.rest:g} s at {REST_CURRENT} A between. ") + f"Approach {min(args.approach_current, max(args.steps)):g} A. "
          f"Peak copper loss {peak_w:.0f} W.")
    print("Expected if gearbox were perfect: " + ", ".join(
        f"{s:g}A={s*KT*GEAR:.0f}N.m/{s*KT*GEAR/(args.arm_mm/1000)/9.81:.1f}kg" for s in args.steps))
    if args.dry_run:
        print("\nDry run: all checks passed, motor was never turned on.")
        return
    print("\nEMERGENCY STOP: press ANY KEY in this window, or double-click tools/STOP.bat, "
          "or pull the USB cable (0.5 s watchdog), or pull the battery.")
    if input("Arm resting at HOME, board in place, everyone clear? type GO: ").strip().upper() != "GO":
        raise SystemExit("Cancelled.")
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)  # clear a STOP left over from a previous run
    while msvcrt is not None and msvcrt.kbhit():
        msvcrt.getch()  # flush typed-ahead keys so they don't trigger a stop

    logger = Logger(o, a, f"{o.serial_number:X}_ramp", rate_hz=50)
    logger.start()
    saved = dict(control_mode=c.config.control_mode, input_mode=c.config.input_mode, vel_limit=c.config.vel_limit,
                 enable_current_mode_vel_limit=c.config.enable_current_mode_vel_limit,
                 enable_overspeed_error=c.config.enable_overspeed_error,
                 current_lim=m.config.current_lim, trap_vel=a.trap_traj.config.vel_limit,
                 trap_acc=a.trap_traj.config.accel_limit, trap_dec=a.trap_traj.config.decel_limit,
                 wd_t=a.config.watchdog_timeout, wd_en=a.config.enable_watchdog,
                 torque_ramp_rate=c.config.torque_ramp_rate, torque_constant=m.config.torque_constant)
    # the ODrive turns input_torque into current with ITS torque_constant - make it match KT, or every
    # step would be the wrong current (default 0.04 would give 2.2x the intended amps)
    m.config.torque_constant = KT
    approach_a = min(args.approach_current, max(args.steps))  # never push harder than the biggest step
    probe_a = min(PROBE_CURRENT, max(args.steps))
    rig = Rig(o, logger, home, m.config.phase_resistance)
    results = []
    try:
        # --- approach: slow trapezoidal move at low current toward the board
        c.config.control_mode = CONTROL_MODE_POSITION_CONTROL
        c.config.input_mode = INPUT_MODE_TRAP_TRAJ
        a.trap_traj.config.vel_limit, a.trap_traj.config.accel_limit, a.trap_traj.config.decel_limit = 2.0, 6.0, 6.0
        c.config.vel_limit = 2 * MAX_VEL  # ODrive hard limit (overspeed error at 1.2x); script aborts at MAX_VEL while pushing
        # OFF: in 0.5.1 this caps torque at vel_gain*(vel_limit-|vel|) = 0.08 N.m even at stall. Speed is
        # policed by this script (MAX_VEL, slip, window) + the ODrive overspeed error + watchdog instead.
        c.config.enable_current_mode_vel_limit = False
        c.config.enable_overspeed_error = True
        m.config.current_lim = approach_a
        c.input_pos = home  # hold where it is
        a.config.watchdog_timeout = WATCHDOG_S
        a.watchdog_feed()
        a.config.enable_watchdog = True
        a.watchdog_feed()
        a.requested_state = AXIS_STATE_CLOSED_LOOP_CONTROL
        t_cl = time.perf_counter()
        while a.current_state != AXIS_STATE_CLOSED_LOOP_CONTROL:  # keep feeding while it enters closed loop
            a.watchdog_feed()
            if a.error or time.perf_counter() - t_cl > 2:
                raise Abort(f"could not enter closed loop (state {a.current_state}, axis error 0x{a.error:X})")
            time.sleep(0.01)
        rig.wait(0.5)
        logger.mark("approach start")
        print("Approaching the board...")
        c.input_pos = home + CONTACT_TURNS - 0.2  # aim slightly past the board so it presses
        t0 = time.perf_counter()
        stalled_since, stall_pos = None, None
        while True:
            rel, vel, iq = rig.check()
            now = time.perf_counter()
            # stall = high current and the POSITION not changing (vel_estimate is too noisy, +-0.2 t/s)
            stalled = abs(iq) > 0.7 * approach_a and now - t0 > 0.5
            if stalled and stalled_since is not None and abs(rel - stall_pos) < 0.02:
                if now - stalled_since > 0.25:  # pressing and not moving for 0.25 s
                    if rel < CONTACT_MIN:
                        break  # pressing on the board
                    raise Abort(f"stalled at {rel:+.2f} turns - hit something before reaching the board")
            elif stalled:
                stalled_since, stall_pos = now, rel
            else:
                stalled_since = None
            if now - t0 > 8:
                raise Abort(f"no contact after 8 s (at {rel:+.2f} turns)")
            time.sleep(0.01)
        rig.contact = rig.rel()
        logger.mark(f"contact at {rig.contact:+.3f} turns")
        print(f"Contact at {rig.contact:+.3f} turns from home ({out_deg(rig.contact):+.1f} deg output).")

        # --- switch to torque control, pressing gently
        c.input_torque = -REST_CURRENT * KT
        # ramp torque instead of stepping it: a sudden step jolts the arm through gearbox backlash/board
        # flex, which looked like a slip and tripped the speed check
        c.config.torque_ramp_rate = TORQUE_RAMP_A_S * KT
        c.config.input_mode = INPUT_MODE_TORQUE_RAMP
        c.config.control_mode = CONTROL_MODE_TORQUE_CONTROL
        m.config.current_lim = max(args.steps)
        rig.pushing = True
        rig.wait(1.0)

        rise_meas = float("nan")
        prev = REST_CURRENT
        for amps in args.steps:
            if not args.sweep:
                rig.cool_down(rise_meas)  # (sweep: cooling would need a rest, which breaks the load history)
            logger.mark(f"step {amps:g}A")
            rig.torque(amps)
            rig.wait(abs(amps - prev) / TORQUE_RAMP_A_S + args.hold)  # ramp, then hold
            iq_avg = abs(a.motor.current_control.Iq_measured)
            if args.sweep:
                r = rig.resistance(0.4)  # at the step current, no extra pulse
            else:
                # winding temperature: resistance at a fixed probe current, so every reading is comparable
                rig.torque(probe_a)
                rig.wait(abs(amps - probe_a) / TORQUE_RAMP_A_S + 0.2)
                r = rig.resistance(0.4)
            if rig.r_cold is None and r == r:
                rig.r_cold = r
            rise_meas = (r / rig.r_cold - 1) / CU_ALPHA if (r == r and rig.r_cold) else float("nan")
            nm = amps * KT * GEAR
            line = (f"{amps:5.1f} A  (Iq {iq_avg:5.2f})  expect {nm:5.1f} N.m out  R {r*1000:6.1f} mOhm  "
                    f"winding rise: measured {rise_meas:+5.1f} C, model {rig.rise_model:+5.1f} C  "
                    f"pos {rig.rel() - rig.contact:+.3f}  ODrive FET {a.fet_thermistor.temperature:.0f} C")
            print(line)
            results.append(line)
            logger.mark(f"end {amps:g}A R={r*1000:.1f}mOhm rise_meas={rise_meas:.1f}C rise_model={rig.rise_model:.1f}C")
            if rise_meas == rise_meas and rise_meas > MAX_RISE:
                raise Abort(f"measured winding rise +{rise_meas:.0f} C")
            if args.sweep:
                prev = amps
            else:
                rig.torque(REST_CURRENT)
                rig.wait(args.rest)
                prev = REST_CURRENT
        logger.mark("ramp complete")
        print(f"\nRamp complete. ODrive FET peak {rig.fet_peak:.0f} C (start {rig.fet_start:.0f} C).")
    except Abort as e:
        logger.mark(f"ABORT: {e}")
        print(f"\n*** ABORT: {e}")
    except KeyboardInterrupt:
        logger.mark("ABORT: Ctrl+C")
        print("\n*** Stopped (Ctrl+C)")
    finally:
        try:
            a.requested_state = AXIS_STATE_IDLE
            time.sleep(0.2)
            a.config.enable_watchdog = saved["wd_en"]
            a.config.watchdog_timeout = saved["wd_t"]
            c.input_torque = 0
            c.config.control_mode, c.config.input_mode = saved["control_mode"], saved["input_mode"]
            c.config.vel_limit = saved["vel_limit"]
            c.config.enable_current_mode_vel_limit = saved["enable_current_mode_vel_limit"]
            c.config.enable_overspeed_error = saved["enable_overspeed_error"]
            c.config.torque_ramp_rate = saved["torque_ramp_rate"]
            m.config.torque_constant = saved["torque_constant"]
            m.config.current_lim = saved["current_lim"]
            a.trap_traj.config.vel_limit = saved["trap_vel"]
            a.trap_traj.config.accel_limit, a.trap_traj.config.decel_limit = saved["trap_acc"], saved["trap_dec"]
            print("Motor OFF (IDLE), settings restored (nothing saved to the ODrive).")
        except Exception as e:  # USB gone: the watchdog will already have stopped the motor
            print(f"Could not restore settings ({e}); ODrive watchdog will have cut the motor.")
        time.sleep(0.6)  # let the logger flush
        print(f"Log: {logger.path}")


if __name__ == "__main__":
    main()
