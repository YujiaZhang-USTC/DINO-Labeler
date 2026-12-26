$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

function Test-PythonExe {
    param([string]$ExePath, [string[]]$ExtraArgs = @())
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $null }
    try {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "SilentlyContinue"
        if ($ExtraArgs.Count -gt 0) {
            $resolved = & $ExePath @ExtraArgs -c "import sys; print(sys.executable if sys.version_info >= (3, 10) else '')" 2>$null
        } else {
            $resolved = & $ExePath -c "import sys; print(sys.executable if sys.version_info >= (3, 10) else '')" 2>$null
        }
        $code = $LASTEXITCODE
        $ErrorActionPreference = $prevEap

        $text = ($resolved | Out-String).Trim()
        if ($code -eq 0 -and -not [string]::IsNullOrWhiteSpace($text)) {
            $line = ($text -split "`r?`n")[0].Trim()
            if ($line -and (Test-Path $line)) {
                return $line
            }
        }
    } catch {
        return $null
    }
    return $null
}

function Find-Python {
    # 1. Local .venv or sibling D:\dino-tracker\.venv
    foreach ($venvExe in @(
        (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
        "D:\dino-tracker\.venv\Scripts\python.exe"
    )) {
        if (Test-Path $venvExe) {
            $ok = Test-PythonExe $venvExe
            if ($ok) { return $ok }
        }
    }

    # 2. PATH python & py launcher
    foreach ($c in @(@("python", @()), @("py", @("-3")))) {
        $cmd = Get-Command $c[0] -ErrorAction SilentlyContinue
        if ($cmd) {
            $ok = Test-PythonExe $cmd.Source $c[1]
            if ($ok) { return $ok }
        }
    }

    # 3. Registry & Conda fallbacks
    $roots = @(
        "E:\DailySoftware2\conda\python.exe",
        "$env:USERPROFILE\miniconda3\python.exe",
        "$env:USERPROFILE\anaconda3\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
    )
    foreach ($p in $roots) {
        if (Test-Path $p) {
            $ok = Test-PythonExe $p
            if ($ok) { return $ok }
        }
    }
    return $null
}

try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  DINO-Labeler Auto-Labeling Workbench Launcher" -ForegroundColor Cyan
    Write-Host "  Directory: $PSScriptRoot" -ForegroundColor DarkGray
    Write-Host "============================================================" -ForegroundColor Cyan

    $py = Find-Python
    if (-not $py) {
        Write-Host "[ERROR] Python 3.10+ was not found on this machine." -ForegroundColor Red
        exit 1
    }

    Write-Host "[INFO] Found Python: $py" -ForegroundColor Green
    $env:PYTHONUTF8 = "1"
    & $py (Join-Path $PSScriptRoot "launch.py") @args
    exit $LASTEXITCODE
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
