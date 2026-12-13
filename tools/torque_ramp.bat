@echo off
rem Double-click to run the stall-torque ramp. Press ANY KEY in this window to stop the motor.
py -3.13 "%~dp0torque_ramp.py" %*
pause
