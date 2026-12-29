@echo off
cd /d "%~dp0" || exit /b 1
docker compose -p optidemand -f compose.yaml -f compose.local-boost.yaml stop
exit /b %errorlevel%
