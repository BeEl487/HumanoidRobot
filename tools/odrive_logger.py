"""Background CSV logger for one ODrive (runs inside odrive_console.py on the same USB connection).

A daemon thread reads the ODrive at a fixed rate and appends one row per sample to
odrive_logs/<serial>_<YYYYmmdd-HHMMSS>.csv (flushed every ~0.5 s, so the file is readable while
the test is still running). `mark(note)` writes a note row, e.g. "added 2 kg", so load steps
can be lined up with the data afterwards.

Columns:
  time        wall clock (ISO, ms)
  t_s         seconds since logging started
  iq_meas_A   measured motor current (the torque-producing current)
  iq_sp_A     commanded motor current
  vbus_V      supply voltage at the ODrive
  ibus_A      current drawn from the supply
  pos_turns   motor-side encoder position (turns, before the gearbox)
  vel_tps     motor-side velocity (turns/s)
  fet_C       ODrive FET (power stage) temperature, C
  state      axis state (1 idle, 8 closed loop, ...)
  axis_err, motor_err, enc_err, ctrl_err   error bitfields (hex, 0 = none)
  note        text from mark(), blank otherwise
"""

from __future__ import annotations

import csv
import datetime as dt
import math
import os
import threading
import time

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "odrive_logs")
COLUMNS = ["time", "t_s", "iq_meas_A", "iq_sp_A", "vbus_V", "ibus_A", "pos_turns", "vel_tps",
           "fet_C", "state", "axis_err", "motor_err", "enc_err", "ctrl_err", "note"]


def _read(getter):
    try:
        return getter()
    except Exception:
        return math.nan


class Logger(threading.Thread):
    def __init__(self, odrv, axis, serial: str, rate_hz: float = 50.0):
        super().__init__(daemon=True)
        self.odrv, self.axis = odrv, axis
        self.period = 1.0 / rate_hz
        os.makedirs(LOG_DIR, exist_ok=True)
        self.path = os.path.join(LOG_DIR, f"{serial}_{dt.datetime.now():%Y%m%d-%H%M%S}.csv")
        self._f = open(self.path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(COLUMNS)
        self._lock = threading.Lock()
        self._pending_note = ""
        self.t0 = time.perf_counter()
        self.peak_iq = 0.0  # |Iq| peak since start (for the console's peak())
        self.peak_t = 0.0
        self.error = None

    def mark(self, note: str):
        with self._lock:
            self._pending_note = (self._pending_note + "; " if self._pending_note else "") + note

    def run(self):
        a, o = self.axis, self.odrv
        cc = a.motor.current_control
        last_flush = time.perf_counter()
        while True:
            start = time.perf_counter()
            t = start - self.t0
            try:
                iq = _read(lambda: cc.Iq_measured)
                row_vals = [
                    iq, _read(lambda: cc.Iq_setpoint), _read(lambda: o.vbus_voltage),
                    _read(lambda: o.ibus), _read(lambda: a.encoder.pos_estimate),
                    _read(lambda: a.encoder.vel_estimate), _read(lambda: a.fet_thermistor.temperature),
                    _read(lambda: a.current_state),
                ]
                errs = [_read(lambda: a.error), _read(lambda: a.motor.error),
                        _read(lambda: a.encoder.error), _read(lambda: a.controller.error)]
            except Exception as e:  # USB unplugged / ODrive rebooted
                self.error = e
                self._f.close()
                return
            with self._lock:
                note, self._pending_note = self._pending_note, ""
            if iq == iq and abs(iq) > self.peak_iq:
                self.peak_iq, self.peak_t = abs(iq), t
            self._w.writerow(
                [dt.datetime.now().isoformat(timespec="milliseconds"), f"{t:.3f}"]
                + [f"{v:.4f}" if isinstance(v, float) else v for v in row_vals]
                + [f"0x{int(e):X}" if e == e else "nan" for e in errs] + [note])
            if start - last_flush > 0.5:
                self._f.flush()
                last_flush = start
            time.sleep(max(0.0, self.period - (time.perf_counter() - start)))
