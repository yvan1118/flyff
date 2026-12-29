# 只打包独立的只读采集器，保留当前助手及其模型、用户设置。
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if ([System.IO.Path]::GetPathRoot($root) -eq [System.IO.Path]::GetPathRoot($env:SystemRoot)) {throw '请从非系统盘的工作目录执行'}
$tempRoot = 'E:\CodexData\临时文件\飞飞助手\采集器'
if (-not (Test-Path -LiteralPath 'E:\')) {throw '未找到 E 盘，请检查存储位置'}
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$env:TEMP = $env:TMP = $tempRoot
$env:PYTHONPATH = "$root\build\wgc_deps"
$env:PYTHONUTF8 = '1'
$env:PYINSTALLER_CONFIG_DIR = $tempRoot
Push-Location -LiteralPath $root
try {
    python -B -X utf8 -m PyInstaller --noconfirm --onefile --windowed --name 飞飞采集器 --paths build/wgc_deps --runtime-tmpdir "$tempRoot" --hidden-import windows_capture --add-data "$root/build/wgc_deps/windows_capture-2.0.1.dist-info/licenses/LICENCE:windows_capture" --specpath build --workpath build/work --distpath dist --log-level WARN sample_capture.py
    if ($LASTEXITCODE -ne 0) {throw "打包异常，退出码 $LASTEXITCODE"}
    Get-FileHash -LiteralPath 'dist/飞飞采集器.exe'
} finally {
    Pop-Location
}
