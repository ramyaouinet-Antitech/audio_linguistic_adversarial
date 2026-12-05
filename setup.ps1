# Windows entry point. Finds any Python >= 3.8 and runs the cross-platform
# installer (OS / GPU detection, right PyTorch build, Python 3.11 via uv if needed).
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#   powershell -ExecutionPolicy Bypass -File setup.ps1 --all
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$candidates = @(
    @{ exe = "py";      args = @("-3") },
    @{ exe = "python";  args = @() },
    @{ exe = "python3"; args = @() }
)
foreach ($c in $candidates) {
    if (Get-Command $c.exe -ErrorAction SilentlyContinue) {
        & $c.exe @($c.args) -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            & $c.exe @($c.args) install.py @args
            exit $LASTEXITCODE
        }
    }
}

Write-Error "No Python >= 3.8 found. Install it from https://www.python.org/downloads/ or run: winget install Python.Python.3.11"
exit 1
