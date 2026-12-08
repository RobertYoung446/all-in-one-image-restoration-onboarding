$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = 'utf-8'
$taskRoot = Split-Path $PSScriptRoot -Parent
$taskPython = 'E:\图像复原实验资源\本地环境\Scripts\python.exe'
Set-Location -LiteralPath $taskRoot
if (-not (Test-Path -LiteralPath $taskPython)) {
    Write-Host '未找到本机适配环境，请查看“开始这里.md”。'
    Read-Host '按回车结束'
    exit 1
}
Write-Host '任务三：All-in-One 图像复原实验'
Write-Host '1 查看当前实验报告'
Write-Host '2 打开结果图片目录'
Write-Host '3 运行环境与指标检查（约几分钟）'
Write-Host '4 运行去噪小样本预训练测试'
Write-Host '5 重跑三组 CPU 短程消融（会覆盖同名实验结果）'
Write-Host '6 重跑五任务与 CDD-11 小样本实验（会覆盖同名结果）'
Write-Host '7 查看大文件存放目录'
Write-Host '0 退出'
$taskChoice = Read-Host '输入编号'
switch ($taskChoice) {
    '1' { Start-Process -FilePath (Join-Path $taskRoot '06_实验报告\本机实际完成情况.md') }
    '2' { Invoke-Item -LiteralPath (Join-Path $taskRoot '05_实验结果\图片') }
    '3' { & $taskPython '运行脚本\本机环境与指标检查.py' }
    '4' { & $taskPython '运行脚本\本机预训练测试.py' --任务 去噪 --数量 3 --裁剪 128 --线程 4 }
    '5' {
        foreach ($taskConfig in @('A_全部提示', 'B_仅深层提示', 'C_仅浅层提示')) {
            & $taskPython '运行脚本\本机短程训练.py' --配置 "05_实验结果\配置\$taskConfig.json"
            if ($LASTEXITCODE -ne 0) { throw "实验失败：$taskConfig" }
        }
        & $taskPython '运行脚本\汇总实验结果.py'
    }
    '6' {
        foreach ($taskConfig in @('五任务_短程验证', 'CDD11_十一类混合退化验证')) {
            & $taskPython '运行脚本\本机短程训练.py' --配置 "05_实验结果\配置\$taskConfig.json"
            if ($LASTEXITCODE -ne 0) { throw "实验失败：$taskConfig" }
        }
        & $taskPython '运行脚本\汇总实验结果.py'
    }
    '7' { Invoke-Item -LiteralPath 'E:\图像复原实验资源' }
    '0' { exit 0 }
    default { Write-Host '未选择有效操作。' }
}
Read-Host '操作结束，按回车关闭'
