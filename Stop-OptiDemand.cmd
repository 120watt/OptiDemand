@echo off
setlocal EnableExtensions EnableDelayedExpansion
rem Safely stop ONLY OptiDemand processes recorded by Start-OptiDemand.cmd
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUN_DIR=%ROOT%\.optidemand_run"

for %%S in (api ui) do (
  if exist "%RUN_DIR%\%%S.pid" (
    set /p PID=<"%RUN_DIR%\%%S.pid"
    if defined PID (
      echo [INFO] Stopping %%S process tree (PID !PID!)...
      taskkill /T /F /PID !PID! >nul 2>&1
    )
    del /q "%RUN_DIR%\%%S.pid" >nul 2>&1
  )
)

echo [OK] OptiDemand launcher processes stopped. (Unrelated apps untouched.)
endlocal
