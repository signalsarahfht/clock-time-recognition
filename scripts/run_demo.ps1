[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$total = [Diagnostics.Stopwatch]::StartNew()
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$examples = @(
    '1cc968372ac03d88.jpg', '07da256940d8d63d.jpg', '000000057965.jpg'
    '000000014855.jpg', '000000091104.jpg', '000000125572.jpg'
    '000000153782.jpg', '000000207620.jpg', '000000247050.jpg'
    '000000303133.jpg', '000000368821.jpg', '000000171067.jpg'
    '000000483806.jpg', '000000515765.jpg', '000000556326.jpg'
    '000000412431.jpg', '08d56f7224bd779a.jpg', '1d8828a6bcf7e7a3.jpg'
    '9f1d7be6702805b1.jpg', '695f529c5fb2f309.jpg', '85f0c226bde8552e.jpg'
    'a5fde90fcaa9f44d.jpg', 'bd5a6841ed41049e.jpg', 'f3667a5e57ce2b99.jpg'
)

function Invoke-ClockDemoStep {
    param([int]$Number, [string]$Title, [string[]]$Arguments)
    Write-Host "`n[$Number/6] $Title"
    Write-Host "python $($Arguments -join ' ')"
    $timer = [Diagnostics.Stopwatch]::StartNew()
    & $python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "第 $Number 步失败，退出码 $LASTEXITCODE。请检查上方报错。"
    }
    Write-Host ('耗时 {0:F2} 秒' -f $timer.Elapsed.TotalSeconds)
}

$previousUtf8 = $env:PYTHONUTF8
$previousEncoding = [Console]::OutputEncoding
Push-Location -LiteralPath $root
try {
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    $env:PYTHONUTF8 = '1'
    foreach ($path in @($python, 'checkpoints/best.pth')) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "缺少文件 $path" }
    }
    New-Item -ItemType Directory -Force -Path 'demo/inputs' | Out-Null
    foreach ($name in $examples) {
        $dest = "demo/inputs/$name"
        if (-not (Test-Path -LiteralPath $dest -PathType Leaf)) {
            $source = "self_test/$name"
            if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
                throw "缺少 $source，请先运行 scripts/prepare_self_test.py。"
            }
            Copy-Item -LiteralPath $source -Destination $dest
        }
    }
    $files = @(Get-ChildItem -LiteralPath 'demo/inputs' -Recurse -File -Force |
        Where-Object { $_.Extension -in '.jpg', '.jpeg', '.png' })
    if ($files.Count -ne $examples.Count) {
        throw "demo/inputs 应有 24 张图片，实际为 $($files.Count) 张。请检查额外图片。"
    }
    $titles = @('普通大表盘，绿框挂钟', '带秒针的数学表盘', '远景小表盘，公园街钟')
    for ($i = 0; $i -lt 3; $i++) {
        Invoke-ClockDemoStep ($i + 1) $titles[$i] @(
            'infer.py', '--image', "demo/inputs/$($examples[$i])", '--ckpt', 'checkpoints/best.pth'
        )
    }
    Invoke-ClockDemoStep 4 '批量推理，0/24，整批送入模型' @(
        'infer.py', '--input', 'demo/inputs', '--output', 'results/demo.csv',
        '--ckpt', 'checkpoints/best.pth', '--batch', '24'
    )
    Write-Host '24/24，批量推理及导出自检完成'
    Write-Host "`n[5/6] 查看 CSV 表头与前五条预测"
    Write-Host 'Get-Content -Encoding UTF8 results/demo.csv -TotalCount 6'
    Get-Content -Encoding UTF8 results/demo.csv -TotalCount 6 | Out-Host
    Invoke-ClockDemoStep 6 '独立核对图片和 CSV' @(
        'validate_csv.py', '--input', 'demo/inputs', '--csv', 'results/demo.csv'
    )
    Write-Host ('彩排通过，共用时 {0:F2} 秒' -f $total.Elapsed.TotalSeconds)
}
finally {
    $env:PYTHONUTF8 = $previousUtf8
    [Console]::OutputEncoding = $previousEncoding
    Pop-Location
}
