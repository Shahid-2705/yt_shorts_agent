@echo off
setlocal
cd /d "%~dp0.."
if not exist "data" mkdir "data"

set "LOG_FILE=data\autopilot.log"
set "PYTHONIOENCODING=utf-8"
echo ============================================================ >> "%LOG_FILE%"
echo [%DATE% %TIME%] Starting YT Shorts Autopilot Run >> "%LOG_FILE%"

echo [0/4] Ensuring local Ollama LLM server is running...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null } catch { Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden; for ($i = 0; $i -lt 15; $i++) { Start-Sleep -Seconds 1; try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; break } catch {} } }" >> "%LOG_FILE%" 2>&1

echo [1/4] Syncing YouTube Analytics across active profiles...
python -u main.py sync-analytics --profile streamers >> "%LOG_FILE%" 2>&1
python -u main.py sync-analytics --profile kids >> "%LOG_FILE%" 2>&1
if exist "secrets\token_comedy.json" (
    python -u main.py sync-analytics --profile comedy >> "%LOG_FILE%" 2>&1
) else (
    echo [SKIP] secrets\token_comedy.json not found; skipping comedy analytics sync. >> "%LOG_FILE%"
)

echo [2/4] Running streamer clipper (rotating across watchlist)...
python -u main.py clip-streamer --profile streamers --count 3 >> "%LOG_FILE%" 2>&1

echo [3/4] Generating Milo ^& Pip kids Short...
python -u main.py generate --genre auto --profile kids >> "%LOG_FILE%" 2>&1

echo [4/4] Checking comedy profile...
if exist "secrets\token_comedy.json" (
    python -u main.py generate-comedy --profile comedy >> "%LOG_FILE%" 2>&1
) else (
    echo [SKIP] secrets\token_comedy.json not found; skipping comedy Short until OAuth is authorized. >> "%LOG_FILE%"
)

echo [%DATE% %TIME%] Autopilot Run Complete >> "%LOG_FILE%"
echo Autopilot run finished. See %LOG_FILE% for details.
endlocal
