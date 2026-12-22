@echo off
rem Double-click to install TalkAway for this Windows user.
rem Runs scripts\setup-windows.ps1. The execution-policy bypass applies to this one run only.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-windows.ps1"
echo.
pause
