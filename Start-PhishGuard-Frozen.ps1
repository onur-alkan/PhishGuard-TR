# Frozen-results-only launcher (no models / no src required)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PyCmd = $null
$PyArgs = @()

$python = Get-Command python -ErrorAction SilentlyContinue
if ($python) {
    $PyCmd = $python.Source
} else {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $PyCmd = $pyLauncher.Source
        $PyArgs = @("-3")
    }
}

if (-not $PyCmd) {
    Write-Error "Neither 'python' nor 'py' was found on PATH. Install Python 3 or add it to PATH, then retry."
    exit 1
}

Write-Host "Using interpreter: $PyCmd $($PyArgs -join ' ')"
Write-Host "PhishGuard TR frozen-only on http://127.0.0.1:8765/"
Write-Host "Live inference disabled. Stop with Ctrl+C"
& $PyCmd @PyArgs -m research_panel.app --frozen-only --host 127.0.0.1 --port 8765
