# PhishGuard TR Research Edition launcher (localhost only)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  Write-Error "Missing .venv Python at $Py"
}
Write-Host "Starting PhishGuard TR Research Edition on http://127.0.0.1:8765/"
Write-Host "Stop with Ctrl+C"
& $Py -m research_panel.app
