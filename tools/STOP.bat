@echo off
rem EMERGENCY STOP for tools/torque_ramp.py: creates tools\STOP, the ramp sees it within ~0.05 s
rem and turns the motor off (IDLE). Safe to double-click any time.
type nul > "%~dp0STOP"
echo STOP sent - motor going to IDLE.
timeout /t 2 >nul
