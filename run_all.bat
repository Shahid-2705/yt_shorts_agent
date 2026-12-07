@echo off
cd /d "%~dp0"

echo [0/4] Ensuring local Ollama LLM server is running...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null } catch { Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden; for ($i = 0; $i -lt 15; $i++) { Start-Sleep -Seconds 1; try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; break } catch {} } }"

echo [1/4] Syncing analytics...
python main.py sync-analytics --profile streamers
python main.py sync-analytics --profile kids
if exist "secrets\token_comedy.json" (
    python main.py sync-analytics --profile comedy
) else (
    echo [SKIP] secrets\token_comedy.json not found; skipping comedy analytics sync.
)

echo [2/4] Running streamer clipper (rotating across watchlist)...
python main.py clip-streamer --profile streamers --count 3

echo [3/4] Generating kids Short...
python main.py generate --genre auto --profile kids

echo [4/4] Checking comedy profile...
if exist "secrets\token_comedy.json" (
    python main.py generate-comedy --profile comedy
) else (
    echo [SKIP] secrets\token_comedy.json not found; skipping comedy Short until OAuth is authorized.
)

echo All done!
pause