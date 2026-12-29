# 在项目根目录使用本地的推理运行库和训练后权重打包，防止打入整套训练环境。
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if ([System.IO.Path]::GetPathRoot($root) -eq [System.IO.Path]::GetPathRoot($env:SystemRoot)) {throw '请从非系统盘的工作目录执行'}
$env:TEMP = Join-Path $root 'build\temp'
$env:TMP = $env:TEMP
$env:PYINSTALLER_CONFIG_DIR = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$env:PYTHONPATH = "$root\build\wgc_deps;$root\build\yolo_runtime"
$env:PYTHONUTF8 = '1'
Push-Location -LiteralPath $root
try {
    python -m PyInstaller --noconfirm --onefile --windowed --name 飞飞助手-YOLO --paths build/wgc_deps --paths build/yolo_runtime --runtime-tmpdir "$env:TEMP" --add-data "$root/models/monsters.onnx:models" --add-data "$root/models/close.onnx:models" --add-binary "$root/build/yolo_runtime/onnxruntime/capi/DirectML.dll:onnxruntime/capi" --add-data "$root/build/yolo_runtime/onnxruntime/LICENSE:onnxruntime" --add-data "$root/build/yolo_runtime/onnxruntime/ThirdPartyNotices.txt:onnxruntime" --add-data "$root/models/LICENSE:models" --add-data "$root/build/wgc_deps/windows_capture-2.0.1.dist-info/licenses/LICENCE:windows_capture" --add-data "$root/tools/yolo_holdout.json:tools" --specpath build --workpath build/work --distpath build/candidate --log-level WARN assistant_app.py
    if ($LASTEXITCODE -ne 0) {throw "打包异常，退出码 $LASTEXITCODE"}
    Get-FileHash -LiteralPath 'build/candidate/飞飞助手-YOLO.exe'
} finally {
    Pop-Location
}
