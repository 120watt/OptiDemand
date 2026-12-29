@echo off
setlocal
title OptiDemand
cd /d "%~dp0" || goto failed
set "stack=docker compose -p optidemand -f compose.yaml -f compose.local-boost.yaml"
echo Starting OptiDemand with LightGBM and XGBoost...
%stack% up -d --build --wait --wait-timeout 180
if errorlevel 1 goto diagnostics
set "url="
for /f "tokens=2 delims=:" %%P in ('%stack% port web 8080') do set "url=http://127.0.0.1:%%P/"
if not defined url goto diagnostics
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; if ((Invoke-RestMethod ($env:url+'api/v1/ready') -TimeoutSec 10).status -ne 'ready') {exit 1}"
if errorlevel 1 goto diagnostics
echo OptiDemand is ready at %url%
echo Closing this window leaves the app running. Use Stop-Docker.cmd to stop it.
start "" "%url%"
timeout /t 5 >nul
exit /b 0

:diagnostics
%stack% ps -a
%stack% logs --tail 25 api web
:failed
echo OptiDemand could not confirm startup. Check the messages above.
pause
exit /b 1
