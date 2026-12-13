@echo off
rem Double-click launcher: ODrive command prompt + live current graph on one USB connection.
rem Extra args pass through, e.g.:  odrive_console.bat --kv 270
py -3.13 "%~dp0odrive_console.py" %*
pause
