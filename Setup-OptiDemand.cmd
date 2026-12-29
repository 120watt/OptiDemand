@echo off
setlocal EnableExtensions
rem Thin wrapper delegating setup cleanly to scripts\optidemand_lifecycle.py
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if exist "%ROOT%\.venv\Scripts\python.exe" (
  "%ROOT%\.venv\Scripts\python.exe" "%ROOT%\scripts\optidemand_lifecycle.py" --root "%ROOT%" setup %*
  exit /b %errorlevel%
)

where uv >nul 2>&1
if not errorlevel 1 (
  uv run --python 3.12 python "%ROOT%\scripts\optidemand_lifecycle.py" --root "%ROOT%" setup %*
  exit /b %errorlevel%
)

echo [ERROR] Missing .venv and 'uv' is not on PATH. Install Python 3.12 and uv: https://docs.astral.sh/uv/
exit /b 1
endlocal
