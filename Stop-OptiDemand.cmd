@echo off
setlocal EnableExtensions
rem Thin wrapper delegating ownership-verified shutdown to scripts\optidemand_lifecycle.py
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo [ERROR] Missing .venv\Scripts\python.exe; refusing unsafe raw-PID shutdown.
  exit /b 4
)

"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\scripts\optidemand_lifecycle.py" --root "%ROOT%" stop %*
exit /b %errorlevel%
endlocal
