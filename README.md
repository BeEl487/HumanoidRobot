# HumanoidRobot

Top half of a humanoid robot (torso on a 2-motor gimbal + two 3-actuator arms), built on MKS
ODrive Mini motor controllers and a Teensy 4.1 / Le Potato compute stack. Goal: train
task-completion models off-device and deploy them for autonomous on-device inference.

Full hardware/software design, wiring assignments, and open decisions:
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — keep it updated as the build changes.

## Layout

- [docs/](docs/) — architecture and design docs
- [firmware/teensy/](firmware/teensy/) — Teensy 4.1 low-level motor control firmware
- [deploy/le_potato/](deploy/le_potato/) — robot control script, runs on the Le Potato
- [deploy/viewer/](deploy/viewer/) — stats/control GUI, runs on your own machine
- [MKS-Odrive-Mini-Firmware/](MKS-Odrive-Mini-Firmware/) — built ODrive Mini firmware binary
- [simulation/](simulation/README.md) — MuJoCo RL simulation track (independent research, see its README for full docs index)
