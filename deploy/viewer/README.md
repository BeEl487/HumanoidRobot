# viewer — robot stats + control GUI (runs on YOUR computer)

A small Tkinter window: live per-joint position/velocity/current/temp,
DC bus voltage, total current, error flags, and a camera-status line
(reserved slot -- no camera hardware chosen yet, see
[../../docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §7). Connects to
[../le_potato/robot_control.py](../le_potato/robot_control.py) over TCP.
Standard library only (`tkinter` + `socket`) -- nothing to install.

## Run it

1. SSH into the Le Potato and start the control script there:
   ```
   ssh user@<le-potato-ip>
   cd HumanoidRobot/deploy/le_potato && python robot_control.py
   ```
2. On your own machine, just launch it:
   ```
   python viewer_app.py
   ```
   The window opens with no connection yet — type the Le Potato's IP (and
   port, default 8765) into the Host/Port fields at the top and click
   **Connect**. Or skip the typing and pass `--host <le-potato-ip>` (and
   optionally `--port`) to connect automatically on launch.

Works over plain LAN, or through an SSH tunnel if you'd rather not expose
the port: `ssh -L 8765:localhost:8765 user@<le-potato-ip>`, then connect to
host `localhost` in the window.

Reconnects automatically if the Le Potato script restarts.
