@echo off
setlocal EnableExtensions
rem OptiDemand Windows Setup Script (project-relative, works from any directory)
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

echo [OptiDemand Setup] Project root: "%ROOT%"

where uv >nul 2>&1
if errorlevel 1 (
  echo [WARN] 'uv' not found on PATH. Falling back to Python check.
  if not exist "%ROOT%\.venv\Scripts\python.exe" (
    echo [ERROR] Missing .venv and 'uv'. Install Python 3.12 and uv: https://docs.astral.sh/uv/
    exit /b 1
  )
) else (
  if not exist "%ROOT%\.venv\Scripts\python.exe" (
    echo [INFO] Creating Python 3.12 virtual environment via uv...
    uv venv --python 3.12 "%ROOT%\.venv" || exit /b 1
  )
)

echo [INFO] Checking Python environment...
"%ROOT%\.venv\Scripts\python.exe" -c "import sys; assert sys.version_info[:2] == (3, 12), sys.version; print('Python OK:', sys.version)" || (
  echo [ERROR] OptiDemand requires Python 3.12 inside .venv.
  exit /b 1
)

if exist "%ROOT%\pyproject.toml" (
  echo [INFO] Ensuring API + ML + dev dependencies are installed (if using uv)...
  where uv >nul 2>&1 && uv pip install --python "%ROOT%\.venv\Scripts\python.exe" -e "%ROOT%[ml,api,dev]"
)

where node >nul 2>&1 || (
  echo [ERROR] Node.js not found on PATH. Install Node 20+ (LTS) and retry.
  exit /b 1
)
where npm.cmd >nul 2>&1 || (
  echo [ERROR] npm.cmd not found on PATH.
  exit /b 1
)

echo [INFO] Installing frontend dependencies (npm ci if lockfile exists)...
pushd "%ROOT%\frontend" || exit /b 1
if exist "package-lock.json" (
  call npm.cmd ci || (popd & exit /b 1)
) else (
  call npm.cmd install || (popd & exit /b 1)
)
echo [INFO] Building frontend production bundle...
call npm.cmd run build || (popd & exit /b 1)
popd

echo [INFO] Running Alembic database migrations...
pushd "%ROOT%" || exit /b 1
"%ROOT%\.venv\Scripts\alembic.exe" upgrade head || (popd & exit /b 1)
popd

echo [OK] OptiDemand setup complete. Run Start-OptiDemand.cmd to launch locally.
endlocal
