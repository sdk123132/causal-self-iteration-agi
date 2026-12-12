# Unified Python entry point with UTF-8 output for Windows PowerShell 5.1.
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = [Console]::OutputEncoding

$python = Join-Path $env:USERPROFILE "anaconda3\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error "Python interpreter not found: $python. Adjust scripts\auto_research.ps1."
    exit 9009
}

$driver = Join-Path $PSScriptRoot "auto_research.py"
& $python $driver @args
exit $LASTEXITCODE
