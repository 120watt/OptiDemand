@echo off
cd /d "%~dp0" || exit /b 1
docker compose -p optidemand -f compose.yaml -f compose.local-boost.yaml up -d --build --wait --wait-timeout 180
exit /b %errorlevel%
