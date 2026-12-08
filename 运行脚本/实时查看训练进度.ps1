param(
    [string]$Experiment = '',
    [string]$StageName = '',
    [ValidateRange(1, 120)][int]$IntervalSeconds = 120,
    [switch]$Once
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$workspacePath = Split-Path -Parent $PSScriptRoot
$recordsDirectory = Join-Path $workspacePath '05_实验结果\记录'
$previousCpuSeconds = $null
$previousSampleTime = $null
$previousProcessId = $null
$previousSource = $null

function Read-SharedText([string]$Path) {
    if (-not [IO.File]::Exists($Path)) { return $null }
    $stream = $null
    $reader = $null
    try {
        # DELETE sharing keeps this reader compatible with atomic status replacement.
        $sharing = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $sharing)
        $reader = New-Object IO.StreamReader($stream, [Text.Encoding]::UTF8, $true)
        return $reader.ReadToEnd()
    } finally {
        if ($null -ne $reader) { $reader.Dispose() }
        elseif ($null -ne $stream) { $stream.Dispose() }
    }
}

function Read-SharedJson([string]$Path) {
    $source = Read-SharedText $Path
    if ([string]::IsNullOrWhiteSpace($source)) { return $null }
    return ConvertFrom-Json -InputObject $source
}

function Format-Value($Value, [string]$Fallback = '尚无记录') {
    if ($null -eq $Value -or [string]::IsNullOrWhiteSpace([string]$Value)) { return $Fallback }
    return [string]$Value
}

function Format-UnixBeijing($UnixTime) {
    if ($null -eq $UnixTime) { return '尚无记录' }
    $instant = [DateTimeOffset]::FromUnixTimeMilliseconds([long]([double]$UnixTime * 1000)).UtcDateTime
    return [TimeZoneInfo]::ConvertTimeFromUtc($instant, [TimeZoneInfo]::FindSystemTimeZoneById('China Standard Time')).ToString('yyyy-MM-dd HH:mm:ss')
}

function Find-TrainingRecord {
    if (-not [string]::IsNullOrWhiteSpace($Experiment)) {
        $directory = Join-Path $recordsDirectory $Experiment
        $file = Join-Path $directory '运行状态.json'
        return [PSCustomObject]@{ Name = $Experiment; Directory = $directory; Path = $file; Training = (Read-SharedJson $file) }
    }
    $candidates = @()
    foreach ($directory in (Get-ChildItem -LiteralPath $recordsDirectory -Directory -ErrorAction SilentlyContinue)) {
        $file = Join-Path $directory.FullName '运行状态.json'
        if (-not [IO.File]::Exists($file)) { continue }
        try {
            $record = Read-SharedJson $file
            if ($null -eq $record) { continue }
            $keys = @($record.PSObject.Properties.Name)
            if ($keys -notcontains '实际训练步数' -or $keys -notcontains '总训练步数' -or $keys -notcontains '进程PID') { continue }
            $aliveProcess = Get-Process -Id ([int]$record.'进程PID') -ErrorAction SilentlyContinue
            $isRunning = $record.'状态' -eq '运行中' -and $null -ne $aliveProcess
            if ($null -ne $aliveProcess) { $aliveProcess.Dispose() }
            $candidates += [PSCustomObject]@{
                Name = $directory.Name; Directory = $directory.FullName; Path = $file
                Training = $record; Running = $isRunning; Modified = [IO.File]::GetLastWriteTimeUtc($file)
            }
        } catch {
            # A concurrent rewrite can be retried on the next refresh.
        }
    }
    return $candidates | Sort-Object -Property @{Expression='Running';Descending=$true}, @{Expression='Modified';Descending=$true} | Select-Object -First 1
}

try { $Host.UI.RawUI.WindowTitle = '图像复原实验：实时训练进度（只读）' } catch { }

do {
    try {
        $selected = Find-TrainingRecord
        if ($null -eq $selected) { throw '尚未找到可监视的正式训练记录。' }
        $trainingDirectory = $selected.Directory
        $statusPath = $selected.Path
        $csvPath = Join-Path $trainingDirectory '训练日志.csv'
        $training = $selected.Training
        $selectedStageName = if (-not [string]::IsNullOrWhiteSpace($StageName)) { $StageName } elseif ($null -ne $training.'实验段名') { [string]$training.'实验段名' } else { '未命名分段' }
        $stagePath = Join-Path $recordsDirectory ('两小时分段任务\' + $selectedStageName + '_执行状态.json')
        $stage = Read-SharedJson $stagePath
        if ($null -ne $stage.'训练状态文件' -and [IO.Path]::GetFullPath([string]$stage.'训练状态文件') -ne [IO.Path]::GetFullPath($statusPath)) { $stage = $null }
        $currentSource = $statusPath + '|' + $selectedStageName
        if ($previousSource -ne $currentSource) {
            $previousCpuSeconds = $null
            $previousSampleTime = $null
            $previousProcessId = $null
            $previousSource = $currentSource
        }
        $logText = Read-SharedText $csvPath
        $lastRow = $null
        if (-not [string]::IsNullOrWhiteSpace($logText)) {
            $lines = @($logText -split '\r?\n' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
            if ($lines.Count -gt 1) {
                $parsed = @((($lines[0] + "`n" + $lines[-1]) | ConvertFrom-Csv))
                if ($parsed.Count -gt 0) { $lastRow = $parsed[-1] }
            }
        }
        $process = $null
        $cpuPercent = $null
        $sampleTime = [DateTime]::UtcNow
        $trainingProcessId = if ($null -ne $training) { $training.'进程PID' } else { $null }
        if ($null -ne $trainingProcessId) {
            $process = Get-Process -Id ([int]$trainingProcessId) -ErrorAction SilentlyContinue
        }
        if ($null -ne $process) {
            $cpuSeconds = $process.TotalProcessorTime.TotalSeconds
            if ($previousProcessId -eq $trainingProcessId -and $null -ne $previousCpuSeconds -and $null -ne $previousSampleTime) {
                $elapsed = ($sampleTime - $previousSampleTime).TotalSeconds
                if ($elapsed -gt 0) {
                    $cpuPercent = [Math]::Max(0, 100 * ($cpuSeconds - $previousCpuSeconds) / $elapsed / [Environment]::ProcessorCount)
                }
            }
            $previousProcessId = $trainingProcessId
            $previousCpuSeconds = $cpuSeconds
            $previousSampleTime = $sampleTime
        } else {
            $previousProcessId = $null
            $previousCpuSeconds = $null
            $previousSampleTime = $null
        }

        if (-not $Once) { Clear-Host }
        $beijingTime = [TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, [TimeZoneInfo]::FindSystemTimeZoneById('China Standard Time'))
        Write-Host '图像复原实验 · 实时训练进度' -ForegroundColor Cyan
        Write-Host ('北京时间：' + $beijingTime.ToString('yyyy-MM-dd HH:mm:ss') + '    刷新间隔：' + $IntervalSeconds + ' 秒')
        Write-Host ('实验：' + $selected.Name + '    分段：' + $selectedStageName)
        $displayStageStatus = if ($null -ne $stage.'状态') { $stage.'状态' } else { $training.'状态' }
        Write-Host ('分段状态：' + (Format-Value $displayStageStatus))
        if ($null -ne $stage.'开始北京时间') { Write-Host ('本段开始：' + $stage.'开始北京时间' + '    计划截止：' + (Format-Value $stage.'截止北京时间')) }
        Write-Host ('本次训练截止：' + (Format-UnixBeijing $training.'本段截止Unix时间'))
        Write-Host ('训练记录状态：' + (Format-Value $training.'状态'))
        if ($null -ne $training) {
            $actualStep = [long]$training.'实际训练步数'
            $totalStep = [long]$training.'总训练步数'
            $ratio = if ($totalStep -gt 0) { 100.0 * $actualStep / $totalStep } else { 0 }
            Write-Host ('训练步数：{0:N0} / {1:N0}（{2:F2}%）' -f $actualStep, $totalStep, $ratio)
            $startingStepKey = $selectedStageName + '起始训练步数'
            if ($null -ne $stage.$startingStepKey) {
                $stageCumulativeSteps = [Math]::Max(0, $actualStep - [long]$stage.$startingStepKey)
                Write-Host ('{0}累计：{1:N0} 步    本次启动新增：{2} 步' -f $selectedStageName, $stageCumulativeSteps, (Format-Value $training.'本段实际训练步数'))
            } else {
                Write-Host ('本次启动新增：' + (Format-Value $training.'本段实际训练步数') + ' 步')
            }
            Write-Host ('最后断点步数：' + (Format-Value $training.'最后断点步数'))
            if ($null -ne $training.'平均每步秒') {
                $secondsPerStep = [double]$training.'平均每步秒'
                $stepsPerHour = if ($secondsPerStep -gt 0) { 3600.0 / $secondsPerStep } else { 0 }
                Write-Host ('平均速度：{0:F3} 秒/步（约 {1:F0} 步/小时）' -f $secondsPerStep, $stepsPerHour)
            }
            Write-Host ('独立验证最佳 PSNR：' + (Format-Value $training.'验证最佳按任务平均PSNR' '尚未验证') + '    最近验证步数：' + (Format-Value $training.'最后验证步数'))
            if ($null -ne $training.'更新Unix时间') {
                $ageSeconds = [Math]::Max(0, ([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 - [double]$training.'更新Unix时间'))
                Write-Host ('训练状态距今：{0:F0} 秒（程序验证/保存时可能暂时不增加步数）' -f $ageSeconds)
            }
        }
        if ($null -ne $lastRow) {
            Write-Host ('最新训练日志：第 {0} 步 · {1} · L1 loss {2} · 学习率 {3}' -f $lastRow.'步数', $lastRow.'任务', $lastRow.'L1损失', $lastRow.'学习率')
        } else { Write-Host '最新训练日志：尚无记录' }
        if ($null -ne $process) {
            $cpuLabel = if ($null -ne $cpuPercent) { '{0:F1}%' -f $cpuPercent } else { '下次刷新显示' }
            Write-Host ('训练进程：存在，PID {0}    CPU：{1}    当前内存：{2:F2} GiB    峰值内存：{3:F2} GiB' -f $process.Id, $cpuLabel, ($process.WorkingSet64 / 1GB), ($process.PeakWorkingSet64 / 1GB)) -ForegroundColor Green
        } else {
            Write-Host ('训练进程：当前不存在（记录 PID ' + (Format-Value $trainingProcessId '-') + '）') -ForegroundColor Yellow
        }
        if ($null -ne $training.'结束原因') { Write-Host ('结束原因：' + $training.'结束原因') -ForegroundColor Yellow }
        Write-Host ''
        Write-Host '该窗口只读监视。暂停/结束后会保留最后进度，不会自动启动训练。'
        Write-Host '关闭窗口或按 Ctrl+C 退出监视；退出监视不停止训练。'
        if ([string]::IsNullOrWhiteSpace($Experiment)) { Write-Host '自动选择：优先正在运行的训练；无运行训练时显示最近的正式记录。' -ForegroundColor DarkGray }
        Write-Host ('训练状态：' + $statusPath) -ForegroundColor DarkGray
        Write-Host ('训练日志：' + $csvPath) -ForegroundColor DarkGray
        if ($null -ne $process) { $process.Dispose() }
    } catch {
        if (-not $Once) { Clear-Host }
        Write-Host ('本次读取未成功，下次刷新重试：' + $_.Exception.Message) -ForegroundColor Yellow
        Write-Host '关闭窗口或按 Ctrl+C 退出。'
    }
    if (-not $Once) { Start-Sleep -Seconds $IntervalSeconds }
} while (-not $Once)
