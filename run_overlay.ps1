$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VirtualEnv = Join-Path $ProjectRoot ".venv"

if (-not (Test-Path $VirtualEnv)) {
    python -m venv $VirtualEnv
}

$Python = Join-Path $VirtualEnv "Scripts\python.exe"
& $Python -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
Set-Location $ProjectRoot
& $Python desktop.py
