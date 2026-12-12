$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

Write-Host "[1/4] 正在创建 Python 虚拟环境 (.venv)..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

Write-Host "[2/4] 正在安装依赖包..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

Write-Host "[3/4] 正在准备离线语音模型与默认热词表..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" -c "from config import ensure_hotwords_file; from asr_engine import ensure_model_downloaded, ensure_whisper_model_downloaded; ensure_hotwords_file(); p, _ = ensure_model_downloaded(); w = ensure_whisper_model_downloaded(); print('SenseVoice ready:', p); print('Whisper ready:', w)"

Write-Host "[4/4] 正在创建桌面快捷方式并启动悬浮窗..." -ForegroundColor Cyan
$desktop = [Environment]::GetFolderPath("Desktop")
$lnkPath = Join-Path $desktop "语音转文字悬浮窗.lnk"
$wsh = New-Object -ComObject WScript.Shell
$sc = $wsh.CreateShortcut($lnkPath)
$sc.TargetPath = "wscript.exe"
$sc.Arguments = "`"$PSScriptRoot\启动语音悬浮窗.vbs`""
$sc.WorkingDirectory = $PSScriptRoot
$iconPath = Join-Path $PSScriptRoot "app_icon.ico"
if (Test-Path $iconPath) {
    $sc.IconLocation = "$iconPath,0"
}
$sc.Save()

$startupDir = [Environment]::GetFolderPath("Startup")
$startupLnk = Join-Path $startupDir "语音转文字悬浮窗.lnk"
Copy-Item -LiteralPath $lnkPath -Destination $startupLnk -Force

Start-Process -FilePath "wscript.exe" -ArgumentList "`"$PSScriptRoot\启动语音悬浮窗.vbs`""
Write-Host "安装完成！桌面已生成「语音转文字悬浮窗」快捷方式，悬浮窗已启动。" -ForegroundColor Green
