<#
.SYNOPSIS
    Starts the FastAPI backend server using the backend/venv virtual environment.
#>

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $repoRoot "backend"
$venvPython = Join-Path $backendDir "venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Error "Virtual environment not found at '$venvPython'. See docs/setup.md to create backend\venv first."
    exit 1
}

Push-Location $backendDir
try {
    & $venvPython -m uvicorn app.main:app --reload --port 8000
} finally {
    Pop-Location
}
