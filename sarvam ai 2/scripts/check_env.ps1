<#
.SYNOPSIS
    Environment readiness check for the AI Video Dubbing PoC (Windows PowerShell).
#>

$ErrorActionPreference = "Continue"

function Resolve-CommandSafe {
    param([Parameter(Mandatory = $true)][string]$Name)
    try {
        return Get-Command $Name -ErrorAction Stop | Select-Object -First 1
    } catch {
        $whereOut = (& where.exe $Name 2>$null | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and $whereOut) {
            return [pscustomobject]@{ Source = $whereOut.Trim() }
        }
        return $null
    }
}

Write-Host "=== AI Video Dubbing PoC - Environment Check ===" -ForegroundColor Cyan

# 1. Python version
$venvPython = Join-Path (Split-Path -Parent $PSScriptRoot) "backend\venv\Scripts\python.exe"
$pythonCmd = Resolve-CommandSafe "python"
if ($pythonCmd) {
    $pyVer = (& $pythonCmd.Source --version 2>&1) | Out-String
    Write-Host ("Python (PATH):      " + $pyVer.Trim())
} else {
    Write-Host "Python (PATH):      NOT FOUND" -ForegroundColor Yellow
}

if (Test-Path $venvPython) {
    $venvVer = (& $venvPython --version 2>&1) | Out-String
    Write-Host ("Python (venv):      " + $venvVer.Trim() + " [" + $venvPython + "]")
} else {
    Write-Host "Python (venv):      not created yet (expected at backend\venv)"
}

# 2. Node.js version
$nodeCmd = Resolve-CommandSafe "node"
if ($nodeCmd) {
    $nodeVer = (& $nodeCmd.Source --version 2>&1) | Out-String
    Write-Host ("Node.js:            " + $nodeVer.Trim())
} else {
    Write-Host "Node.js:            NOT FOUND" -ForegroundColor Yellow
}

# 3. FFmpeg version (first line)
$ffmpegCmd = Resolve-CommandSafe "ffmpeg"
if ($ffmpegCmd) {
    $ffmpegLine = (& $ffmpegCmd.Source -version 2>&1 | Select-Object -First 1) | Out-String
    Write-Host ("FFmpeg:             " + $ffmpegLine.Trim())
} else {
    Write-Host "FFmpeg:             NOT FOUND" -ForegroundColor Yellow
}

# 4. ffprobe presence
$ffprobeCmd = Resolve-CommandSafe "ffprobe"
if ($ffprobeCmd) {
    $ffprobeLine = (& $ffprobeCmd.Source -version 2>&1 | Select-Object -First 1) | Out-String
    Write-Host ("ffprobe:            FOUND (" + $ffprobeLine.Trim() + ")")
} else {
    Write-Host "ffprobe:            NOT FOUND" -ForegroundColor Yellow
}

# 5. NVIDIA GPU summary via nvidia-smi
$nvidiaCmd = Resolve-CommandSafe "nvidia-smi"
if ($nvidiaCmd) {
    $gpuInfo = & $nvidiaCmd.Source --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
    if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
        $gpuSummary = ($gpuInfo | ForEach-Object { $_.ToString().Trim() }) -join "; "
        Write-Host ("NVIDIA GPU:         " + $gpuSummary)
    } else {
        Write-Host "NVIDIA GPU:         no NVIDIA GPU"
    }
} else {
    Write-Host "NVIDIA GPU:         no NVIDIA GPU"
}

# 6. Free disk space on current drive
$driveName = (Get-Location).Drive.Name
if (-not $driveName) { $driveName = "C" }
try {
    $driveInfo = [System.IO.DriveInfo]::new($driveName + ":\")
    $freeGb = [math]::Round($driveInfo.AvailableFreeSpace / 1GB, 2)
    Write-Host ("Free Disk (" + $driveName + ":):    " + $freeGb + " GB")
} catch {
    $drive = Get-PSDrive -Name $driveName -ErrorAction SilentlyContinue
    if ($drive -and $null -ne $drive.Free) {
        $freeGb = [math]::Round($drive.Free / 1GB, 2)
        Write-Host ("Free Disk (" + $driveName + ":):    " + $freeGb + " GB")
    } else {
        Write-Host "Free Disk:          unavailable"
    }
}

# 7. Total RAM
try {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop
    $ramGb = [math]::Round($cs.TotalPhysicalMemory / 1GB, 2)
    Write-Host ("Total RAM:          " + $ramGb + " GB")
} catch {
    try {
        Add-Type -AssemblyName Microsoft.VisualBasic -ErrorAction Stop
        $ci = New-Object Microsoft.VisualBasic.Devices.ComputerInfo
        $ramGb = [math]::Round($ci.TotalPhysicalMemory / 1GB, 2)
        Write-Host ("Total RAM:          " + $ramGb + " GB")
    } catch {
        Write-Host "Total RAM:          unavailable"
    }
}

# 8. PyTorch & CUDA availability
$targetPython = $null
$targetLabel = ""
if (Test-Path $venvPython) {
    $targetPython = $venvPython
    $targetLabel = "venv"
} elseif ($pythonCmd) {
    $targetPython = $pythonCmd.Source
    $targetLabel = "PATH"
}

if ($targetPython) {
    $torchCheck = & $targetPython -c "import torch; print(f'installed (version={torch.__version__}, cuda_available={torch.cuda.is_available()}, device_count={torch.cuda.device_count()})')" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host ("PyTorch (" + $targetLabel + "):    " + ($torchCheck | Out-String).Trim())
    } else {
        Write-Host ("PyTorch (" + $targetLabel + "):    not installed")
    }
} else {
    Write-Host "PyTorch:            unavailable (Python not found)"
}
