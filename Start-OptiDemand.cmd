@echo off
setlocal EnableExtensions
rem Thin wrapper delegating safe loopback startup to scripts\optidemand_lifecycle.py
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo [ERROR] Missing .venv\Scripts\python.exe. Run Setup-OptiDemand.cmd first.
  exit /b 1
)

"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\scripts\optidemand_lifecycle.py" --root "%ROOT%" start %*
exit /b %errorlevel%
endlocal
