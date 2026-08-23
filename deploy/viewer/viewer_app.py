#!/usr/bin/env python3
"""Viewer/controller app -- run this on YOUR machine, not the robot.

Connects to robot_control.py (running on the Le Potato) over TCP, shows
live stats (per-joint position/velocity/current, bus voltage, total current,
errors), and lets you send joint targets back.

Usage:
    python viewer_app.py                              # opens with no connection; enter address in the window
    python viewer_app.py --host <le-potato-ip>         # connects immediately on launch
    python viewer_app.py --host <le-potato-ip> --port 8765

Uses only the Python standard library (tkinter + socket) so there's nothing
to install on the controlling computer.
"""

from __future__ import annotations

import argparse
import json
import queue
import socket
import threading
import tkinter as tk
from tkinter import ttk


class Connection:
    """Background thread: reads telemetry lines, queues them; sends commands.

    Not started until connect_to() is called, so the viewer can open with no
    address configured yet and connect later from the GUI.
    """

    def __init__(self, telemetry_queue: "queue.Queue[dict]"):
        self.host: str | None = None
        self.port: int | None = None
        self._queue = telemetry_queue
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def connect_to(self, host: str, port: int) -> None:
        """(Re)start the background connection thread against a new address."""
        self.stop()
        self.host = host
        self.port = port
        self._stop = threading.Event()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread:
            self._thread.join(timeout=2)

    def send_command(self, msg: dict) -> None:
        if not self._sock:
            return
        try:
            self._sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
        except OSError:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._sock = socket.create_connection((self.host, self.port), timeout=5)
                self._queue.put({"type": "_status", "connected": True})
                buf = b""
                self._sock.settimeout(1.0)
                while not self._stop.is_set():
                    try:
                        chunk = self._sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            self._queue.put(json.loads(line.decode("utf-8")))
                        except ValueError:
                            pass
            except OSError:
                pass
            finally:
                self._queue.put({"type": "_status", "connected": False})
                if self._sock:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                self._sock = None
            if not self._stop.is_set():
                self._stop.wait(2.0)


class ViewerApp:
    def __init__(self, root: tk.Tk, host: str | None, port: int):
        self.root = root
        self.root.title("Robot Control")
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._conn = Connection(self._queue)
        self._joint_rows: dict[str, dict[str, tk.StringVar]] = {}
        self._target_entries: dict[str, tk.Entry] = {}

        self._build_ui()
        if host:
            self._host_entry.delete(0, "end")
            self._host_entry.insert(0, host)
            self._port_entry.delete(0, "end")
            self._port_entry.insert(0, str(port))
            self._connect()
        self.root.after(100, self._poll_queue)

    def _connect(self) -> None:
        host = self._host_entry.get().strip()
        if not host:
            return
        try:
            port = int(self._port_entry.get().strip())
        except ValueError:
            self.status_var.set("Invalid port")
            return
        self.root.title(f"Robot Control — {host}:{port}")
        self.status_var.set("connecting...")
        self._conn.connect_to(host, port)

    def _build_ui(self) -> None:
        connect_bar = ttk.Frame(self.root, padding=8)
        connect_bar.pack(fill="x")
        ttk.Label(connect_bar, text="Host:").pack(side="left")
        self._host_entry = ttk.Entry(connect_bar, width=20)
        self._host_entry.insert(0, "localhost")
        self._host_entry.pack(side="left", padx=(2, 8))
        ttk.Label(connect_bar, text="Port:").pack(side="left")
        self._port_entry = ttk.Entry(connect_bar, width=6)
        self._port_entry.insert(0, "8765")
        self._port_entry.pack(side="left", padx=(2, 8))
        ttk.Button(connect_bar, text="Connect", command=self._connect).pack(side="left")
        for entry in (self._host_entry, self._port_entry):
            entry.bind("<Return>", lambda _e: self._connect())

        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        self.status_var = tk.StringVar(value="not connected")
        ttk.Label(top, textvariable=self.status_var, font=("", 11, "bold")).pack(side="left")
        self.vbus_var = tk.StringVar(value="VBUS: -- V")
        self.current_var = tk.StringVar(value="Total current: -- A")
        ttk.Label(top, textvariable=self.vbus_var).pack(side="right", padx=10)
        ttk.Label(top, textvariable=self.current_var).pack(side="right", padx=10)

        table = ttk.Frame(self.root, padding=8)
        table.pack(fill="both", expand=True)
        headers = ["Joint", "Pos (rad)", "Vel (rad/s)", "Current (A)", "Temp (°C)", "Set target", ""]
        for col, text in enumerate(headers):
            ttk.Label(table, text=text, font=("", 9, "bold")).grid(row=0, column=col, padx=4, pady=2)

        self.camera_var = tk.StringVar(value="Camera: not available")
        ttk.Label(self.root, textvariable=self.camera_var, padding=8).pack(fill="x")

        self.errors_var = tk.StringVar(value="")
        ttk.Label(self.root, textvariable=self.errors_var, foreground="red", padding=8).pack(fill="x")

        self._table = table

    def _ensure_joint_row(self, name: str) -> None:
        if name in self._joint_rows:
            return
        row = len(self._joint_rows) + 1
        vars_ = {
            "pos": tk.StringVar(value="--"),
            "vel": tk.StringVar(value="--"),
            "current": tk.StringVar(value="--"),
            "temp": tk.StringVar(value="--"),
        }
        ttk.Label(self._table, text=name).grid(row=row, column=0, sticky="w", padx=4)
        ttk.Label(self._table, textvariable=vars_["pos"]).grid(row=row, column=1)
        ttk.Label(self._table, textvariable=vars_["vel"]).grid(row=row, column=2)
        ttk.Label(self._table, textvariable=vars_["current"]).grid(row=row, column=3)
        ttk.Label(self._table, textvariable=vars_["temp"]).grid(row=row, column=4)

        entry = ttk.Entry(self._table, width=8)
        entry.grid(row=row, column=5, padx=4)
        entry.insert(0, "0.0")
        self._target_entries[name] = entry

        def send(_name=name, _entry=entry):
            try:
                value = float(_entry.get())
            except ValueError:
                return
            self._conn.send_command({"cmd": "set_targets", "targets": {_name: value}})

        ttk.Button(self._table, text="Send", command=send).grid(row=row, column=6, padx=4)
        self._joint_rows[name] = vars_

    def _poll_queue(self) -> None:
        try:
            while True:
                msg = self._queue.get_nowait()
                self._handle_message(msg)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _handle_message(self, msg: dict) -> None:
        if msg.get("type") == "_status":
            connected = msg.get("connected")
            self.status_var.set("Connected" if connected else "Disconnected — retrying...")
            return
        if msg.get("type") != "telemetry":
            return

        self.status_var.set("Connected")
        self.vbus_var.set(f"VBUS: {msg.get('vbus_voltage', 0):.2f} V")
        self.current_var.set(f"Total current: {msg.get('total_current_a', 0):.2f} A")
        self.camera_var.set(
            "Camera: available" if msg.get("camera_available") else "Camera: not available (no hardware chosen yet)"
        )
        errors = msg.get("errors") or []
        self.errors_var.set(("Errors: " + ", ".join(errors)) if errors else "")

        for name, j in msg.get("joints", {}).items():
            self._ensure_joint_row(name)
            v = self._joint_rows[name]
            v["pos"].set(f"{j.get('pos', 0):.3f}")
            v["vel"].set(f"{j.get('vel', 0):.3f}")
            v["current"].set(f"{j.get('iq_current_a', 0):.2f}")
            temp = j.get("temp_c")
            v["temp"].set(f"{temp:.1f}" if temp is not None else "--")

    def on_close(self) -> None:
        self._conn.stop()
        self.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=None,
                         help="Le Potato IP/hostname (or 'localhost' via SSH tunnel). "
                              "Omit to launch with no connection and enter it in the window.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    root = tk.Tk()
    app = ViewerApp(root, args.host, args.port)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
