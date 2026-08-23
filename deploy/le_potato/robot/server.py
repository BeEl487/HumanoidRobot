"""TCP server the viewer/controller app connects to.

Plain newline-delimited JSON over TCP -- no extra dependencies, works
through an SSH tunnel or plain LAN. One thread per connected viewer.

  Le Potato -> viewer: one {"type": "telemetry", ...} line per broadcast tick
                        (RobotState.to_dict(), see robot/state.py)
  viewer -> Le Potato: {"cmd": "set_targets", "targets": {"<joint>": <rad>, ...}}
                        forwarded to the main loop via on_command.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Callable

from robot.state import RobotState


class TelemetryServer:
    def __init__(
        self,
        host: str,
        port: int,
        get_state: Callable[[], RobotState],
        on_command: Callable[[dict], None],
        broadcast_hz: float,
    ):
        self._host = host
        self._port = port
        self._get_state = get_state
        self._on_command = on_command
        self._period = 1.0 / broadcast_hz
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._stop = threading.Event()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> None:
        self._sock.bind((self._host, self._port))
        self._sock.listen(5)
        self._accept_thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._client_loop, args=(conn, addr), daemon=True).start()

    def _client_loop(self, conn: socket.socket, addr) -> None:
        conn.settimeout(0.5)
        reader = threading.Thread(target=self._recv_loop, args=(conn,), daemon=True)
        reader.start()
        try:
            while not self._stop.is_set():
                line = json.dumps(self._get_state().to_dict()) + "\n"
                conn.sendall(line.encode("utf-8"))
                time.sleep(self._period)
        except OSError:
            pass
        finally:
            conn.close()

    def _recv_loop(self, conn: socket.socket) -> None:
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            if not chunk:
                return
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                self._on_command(msg)
