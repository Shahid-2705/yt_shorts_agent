param(
    [string]$Time = "09:00",
    [string]$TaskName = "YTShortsAgentAutopilot"
)

$ErrorActionPreference = "Stop"

if ($Time -notmatch '^(?:[01]\d|2[0-3]):[0-5]\d$') {
    throw "Invalid -Time '$Time'. Expected 24-hour HH:MM format (e.g. 09:00 or 18:30)."
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BatchPath = Join-Path $RepoRoot "scripts\run_all.bat"

if (-not (Test-Path $BatchPath)) {
    throw "Missing batch script at $BatchPath"
}

$Cmd = "`"$BatchPath`""
Write-Host "Registering Windows Task Scheduler job '$TaskName' daily at $Time -> $BatchPath"

schtasks /Create /TN $TaskName /TR $Cmd /SC DAILY /ST $Time /F
if ($LASTEXITCODE -ne 0) {
    throw "schtasks /Create failed with exit code $LASTEXITCODE"
}

Write-Host "Installed daily autopilot task '$TaskName' at $Time."
Write-Host "Verify with: schtasks /Query /TN $TaskName /V /FO LIST"
