# GitHub リリース補助（release.py を呼ぶだけの薄いラッパー）
#   .\release.ps1 --dry-run   … 検査と準備だけ（何も変更しない）
#   .\release.ps1             … tag 作成 → push → gh release create
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "python が見つかりません。" -ForegroundColor Red
    exit 1
}
& python release.py @args
exit $LASTEXITCODE
