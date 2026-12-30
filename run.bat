@echo off
setlocal

set "PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Python environment not found: "%PYTHON%"
    echo Create it with: py -3.12 -m venv venv
    exit /b 1
)

pushd "%~dp0"
"%PYTHON%" -m src.seed_demo
if errorlevel 1 (
    echo Demo map setup failed. The server was not started.
    popd
    exit /b 1
)
popd

start "RoadGuard server" /D "%~dp0" "%PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
powershell -NoProfile -Command "$deadline=(Get-Date).AddSeconds(30); do { try { $health=Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 2 -ErrorAction Stop; if ($health.status -eq 'ok') { Start-Process 'http://127.0.0.1:8000/'; exit 0 } } catch { Start-Sleep -Milliseconds 500 } } while ((Get-Date) -lt $deadline); Write-Error 'RoadGuard did not become ready on port 8000.'; exit 1"
exit /b %errorlevel%
