@echo off
setlocal EnableExtensions
rem OptiDemand Windows Launcher (project-relative, checks ports, verifies readiness, stores PIDs)
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "RUN_DIR=%ROOT%\.optidemand_run"
set "API_PORT=8000"
set "UI_PORT=5173"

if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo [ERROR] Missing .venv\Scripts\python.exe. Run Setup-OptiDemand.cmd first.
  exit /b 1
)
if not exist "%ROOT%\frontend\dist\index.html" (
  echo [ERROR] Missing frontend\dist\index.html. Run Setup-OptiDemand.cmd first.
  exit /b 1
)

if not exist "%RUN_DIR%" mkdir "%RUN_DIR%"

rem Check for port conflicts before launching (never kill unrelated processes!)
powershell -NoProfile -Command "$c = Get-NetTCPConnection -LocalPort %API_PORT% -State Listen -ErrorAction SilentlyContinue; if ($c) { exit 2 }"
if errorlevel 2 (
  echo [ERROR] Port %API_PORT% is already in use. Stop existing service or free port %API_PORT% before launching.
  exit /b 1
)
powershell -NoProfile -Command "$c = Get-NetTCPConnection -LocalPort %UI_PORT% -State Listen -ErrorAction SilentlyContinue; if ($c) { exit 2 }"
if errorlevel 2 (
  echo [ERROR] Port %UI_PORT% is already in use. Stop existing service or free port %UI_PORT% before launching.
  exit /b 1
)

echo [INFO] Starting FastAPI backend on http://127.0.0.1:%API_PORT% ...
powershell -NoProfile -Command ^
  "$p = Start-Process -FilePath '%ROOT%\.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','optidemand.api.main:app','--host','127.0.0.1','--port','%API_PORT%' -WorkingDirectory '%ROOT%' -RedirectStandardOutput '%RUN_DIR%\api.out.log' -RedirectStandardError '%RUN_DIR%\api.err.log' -WindowStyle Hidden -PassThru; Set-Content -Path '%RUN_DIR%\api.pid' -Value $p.Id" || exit /b 1

echo [INFO] Starting OptiDemand frontend preview on http://127.0.0.1:%UI_PORT% ...
powershell -NoProfile -Command ^
  "$p = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','npm.cmd run preview -- --host 127.0.0.1 --port %UI_PORT% --strictPort' -WorkingDirectory '%ROOT%\frontend' -RedirectStandardOutput '%RUN_DIR%\ui.out.log' -RedirectStandardError '%RUN_DIR%\ui.err.log' -WindowStyle Hidden -PassThru; Set-Content -Path '%RUN_DIR%\ui.pid' -Value $p.Id" || exit /b 1

echo [INFO] Waiting for backend readiness...
powershell -NoProfile -Command ^
  "$ok = $false; for ($i = 0; $i -lt 40; $i++) { try { $r = Invoke-RestMethod 'http://127.0.0.1:%API_PORT%/api/v1/health' -TimeoutSec 2; if ($r.status -eq 'ok') { $ok = $true; break } } catch {}; Start-Sleep -Milliseconds 500 }; if (-not $ok) { exit 3 }"
if errorlevel 3 (
  echo [ERROR] Backend failed health check. Inspect "%RUN_DIR%\api.err.log".
  call "%ROOT%\Stop-OptiDemand.cmd"
  exit /b 1
)

echo [INFO] Waiting for frontend readiness...
powershell -NoProfile -Command ^
  "$ok = $false; for ($i = 0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest 'http://127.0.0.1:%UI_PORT%/' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}; Start-Sleep -Milliseconds 500 }; if (-not $ok) { exit 3 }"
if errorlevel 3 (
  echo [ERROR] Frontend failed readiness check. Inspect "%RUN_DIR%\ui.err.log".
  call "%ROOT%\Stop-OptiDemand.cmd"
  exit /b 1
)

echo [OK] OptiDemand is live!
echo      UI:   http://127.0.0.1:%UI_PORT%/
echo      API:  http://127.0.0.1:%API_PORT%/docs
echo      Stop: Stop-OptiDemand.cmd
if "%OPTIDEMAND_NO_BROWSER%"=="1" goto :eof
start "" "http://127.0.0.1:%UI_PORT%/"
endlocal
