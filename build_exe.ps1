# StreamClip の単体 exe をビルドする（build_exe.py を呼ぶだけの薄いラッパー）
#   .\build_exe.ps1                     … dist\StreamClip.exe
#   .\build_exe.ps1 --variant cpu       … dist\StreamClip_cpu.exe
# 実行がブロックされる場合:  powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "python が見つかりません。Python 3.12 を入れて、PowerShell を開き直してください。" -ForegroundColor Red
    exit 1
}
& python build_exe.py @args
exit $LASTEXITCODE
