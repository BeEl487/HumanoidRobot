# le_potato — robot control (runs on the Le Potato)

The Le Potato is the robot's main onboard compute (see
[../../docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md) §5) -- it talks to the
Teensy 4.1 over USB serial (Teensy owns the 3 CAN buses to the 8 ODrive
Minis) and serves live state to the [viewer app](../viewer/) over the LAN.

## Run it

```
cd deploy/le_potato
python robot_control.py                          # simulated telemetry, no hardware needed
python robot_control.py --real-hardware --serial-port /dev/ttyACM0
```

Typical flow: SSH into the Le Potato, run `robot_control.py` there. On your
own machine, run `../viewer/viewer_app.py --host <le-potato-ip>` -- the
viewer window pops up locally and connects to the control script over TCP
(works over plain LAN or through an SSH tunnel: `ssh -L 8765:localhost:8765
user@le-potato` then `--host localhost`).

`--real-hardware` requires the Teensy firmware to speak the wire protocol
documented in `robot/teensy_link.py` -- it doesn't yet (see
`firmware/teensy/src/main.cpp`, currently a receive-only CAN listener).
Until that firmware work lands, simulated mode is what actually runs.

## Layout

- `robot_control.py` -- the single entry point / control loop.
- `robot/teensy_link.py` -- USB serial link to the Teensy (real + simulated).
- `robot/state.py` -- `RobotState`, the shared live snapshot (joint
  pos/vel/current, bus voltage, total current, errors).
- `robot/server.py` -- TCP server the viewer app connects to.
- `robot/camera.py` -- reserved camera interface; no hardware chosen yet
  (docs/ARCHITECTURE.md §7). Swap `NullCamera` for a real implementation
  once that's decided -- nothing else needs to change.
- `config.py` -- joint list, serial port, network host/port.
