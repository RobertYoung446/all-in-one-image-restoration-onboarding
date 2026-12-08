param([switch]$自检, [switch]$界面自检, [switch]$预览)

$ErrorActionPreference = 'Stop'
$workspacePath = Split-Path -Parent $PSScriptRoot
$controlDirectory = Join-Path $workspacePath '05_实验结果\记录\手动训练控制'
$controllerPath = Join-Path $controlDirectory '手动控制状态.json'
$pausePath = Join-Path $controlDirectory '暂停请求.json'
$runnerPath = Join-Path $PSScriptRoot '手动训练入口.py'
$pythonPath = Join-Path $workspacePath 'Anaconda环境\envs\图像复原训练\python.exe'
$recordsDirectory = Join-Path $workspacePath '05_实验结果\记录'
$logDirectory = Join-Path $workspacePath '运行日志\手动训练'
$weightDirectory = Join-Path $workspacePath '模型权重\正式分段训练'
$experiments = @(
    [PSCustomObject]@{ Label = 'A 组：全部提示层（1、2、3）'; Name = '正式训练_A_全部提示'; Config = '正式训练_A_全部提示.json' },
    [PSCustomObject]@{ Label = 'B 组：仅深层提示（3）'; Name = '正式训练_B_仅深层提示'; Config = '正式训练_B_仅深层提示.json' },
    [PSCustomObject]@{ Label = 'C 组：仅浅层提示（1）'; Name = '正式训练_C_仅浅层提示'; Config = '正式训练_C_仅浅层提示.json' }
)
[IO.Directory]::CreateDirectory($controlDirectory) | Out-Null

function Read-SharedText([string]$Path) {
    if (-not [IO.File]::Exists($Path)) { return $null }
    $stream = $null
    $reader = $null
    try {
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

function Write-AtomicJson([string]$Path, $Value) {
    $tempPath = $Path + '.' + [Guid]::NewGuid().ToString('N') + '.临时'
    $bytes = [Text.Encoding]::UTF8.GetBytes(($Value | ConvertTo-Json -Depth 8))
    try {
        $stream = [IO.File]::Open($tempPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
        try { $stream.Write($bytes, 0, $bytes.Length); $stream.Flush($true) } finally { $stream.Dispose() }
        if ([IO.File]::Exists($Path)) { [IO.File]::Replace($tempPath, $Path, $null) }
        else { [IO.File]::Move($tempPath, $Path) }
    } finally { if ([IO.File]::Exists($tempPath)) { [IO.File]::Delete($tempPath) } }
}

function Get-ProcessAlive($ProcessId) {
    if ($null -eq $ProcessId -or [int]$ProcessId -le 0) { return $false }
    $process = Get-Process -Id ([int]$ProcessId) -ErrorAction SilentlyContinue
    if ($null -eq $process) { return $false }
    $process.Dispose()
    return $true
}

function Format-UnixLocal($Value) {
    if ($null -eq $Value) { return '暂无' }
    return [DateTimeOffset]::FromUnixTimeMilliseconds([long]([double]$Value * 1000)).ToLocalTime().ToString('yyyy-MM-dd HH:mm:ss')
}

function Format-Value($Value, [string]$Fallback = '暂无') {
    if ($null -eq $Value -or [string]::IsNullOrWhiteSpace([string]$Value)) { return $Fallback }
    return [string]$Value
}

function Get-TrainingRecord([string]$Name) {
    $directory = Join-Path $recordsDirectory $Name
    $statusPath = Join-Path $directory '运行状态.json'
    $status = Read-SharedJson $statusPath
    $lastRow = $null
    $source = Read-SharedText (Join-Path $directory '训练日志.csv')
    if (-not [string]::IsNullOrWhiteSpace($source)) {
        $lines = @($source -split '\r?\n' | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        if ($lines.Count -gt 1) {
            $parsed = @(($lines[0] + "`n" + $lines[-1]) | ConvertFrom-Csv)
            if ($parsed.Count -gt 0) { $lastRow = $parsed[-1] }
        }
    }
    return [PSCustomObject]@{ Directory = $directory; Path = $statusPath; Status = $status; LastRow = $lastRow }
}

if ($自检) {
    $controller = Read-SharedJson $controllerPath
    $result = [ordered]@{
        窗口脚本 = $PSCommandPath
        自动刷新秒 = 120
        启动时自动训练 = $false
        定时暂停 = $false
        Python存在 = [IO.File]::Exists($pythonPath)
        入口存在 = [IO.File]::Exists($runnerPath)
        控制目录 = $controlDirectory
        控制记录 = $controller
        实验 = @($experiments | ForEach-Object {
            $configPath = Join-Path $workspacePath ('05_实验结果\配置\' + $_.Config)
            $record = Get-TrainingRecord $_.Name
            [ordered]@{ 实验编号 = $_.Name; 配置存在 = [IO.File]::Exists($configPath); 步数 = $record.Status.'实际训练步数'; 状态 = $record.Status.'状态' }
        })
    }
    $result | ConvertTo-Json -Depth 8
    exit 0
}

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[Windows.Forms.Application]::EnableVisualStyles()
$pathHasher = [Security.Cryptography.SHA256]::Create()
try { $pathHash = [BitConverter]::ToString($pathHasher.ComputeHash([Text.Encoding]::UTF8.GetBytes($workspacePath.ToLowerInvariant()))).Replace('-', '').Substring(0, 16) }
finally { $pathHasher.Dispose() }
$mutexName = 'Local\PromptIRManualControl_' + $pathHash
$createdNew = $false
$windowMutex = New-Object Threading.Mutex($true, $mutexName, [ref]$createdNew)
if (-not $createdNew) {
    [Windows.Forms.MessageBox]::Show('训练控制台已经打开，请切换到已有窗口。', '图像复原实验') | Out-Null
    $windowMutex.Dispose()
    exit 0
}

$script:launchProcessId = $null
$script:launchToken = $null
$script:launchExperiment = $null
$script:controllerState = $null
$script:activeRecord = $null
$script:closeAfterPause = $false
$script:allowClose = $false
$script:updatingSelection = $false
$script:pendingRequest = $false

$form = New-Object Windows.Forms.Form
$form.Text = '图像复原实验 · 手动训练控制台'
$form.Size = New-Object Drawing.Size(920, 690)
$form.MinimumSize = New-Object Drawing.Size(920, 650)
$form.StartPosition = 'CenterScreen'
$form.Font = New-Object Drawing.Font('Microsoft YaHei UI', 10)

$heading = New-Object Windows.Forms.Label
$heading.Text = '手动开始、续训与安全暂停'
$heading.Font = New-Object Drawing.Font('Microsoft YaHei UI', 17, [Drawing.FontStyle]::Bold)
$heading.Location = New-Object Drawing.Point(24, 18)
$heading.Size = New-Object Drawing.Size(830, 40)
$form.Controls.Add($heading)

$description = New-Object Windows.Forms.Label
$description.Text = '由你决定何时训练；暂停会完成当前一步、保存断点，然后释放训练资源。'
$description.Location = New-Object Drawing.Point(25, 66)
$description.Size = New-Object Drawing.Size(830, 28)
$form.Controls.Add($description)

$selectLabel = New-Object Windows.Forms.Label
$selectLabel.Text = '选择实验：'
$selectLabel.Location = New-Object Drawing.Point(25, 110)
$selectLabel.Size = New-Object Drawing.Size(105, 28)
$form.Controls.Add($selectLabel)
$selector = New-Object Windows.Forms.ComboBox
$selector.DropDownStyle = 'DropDownList'
$selector.Location = New-Object Drawing.Point(125, 107)
$selector.Size = New-Object Drawing.Size(370, 32)
$experiments | ForEach-Object { $selector.Items.Add($_.Label) | Out-Null }
$selector.SelectedIndex = 0
$form.Controls.Add($selector)

$startButton = New-Object Windows.Forms.Button
$startButton.Text = '开始 / 继续训练'
$startButton.Location = New-Object Drawing.Point(25, 154)
$startButton.Size = New-Object Drawing.Size(190, 44)
$form.Controls.Add($startButton)
$pauseButton = New-Object Windows.Forms.Button
$pauseButton.Text = '保存并暂停'
$pauseButton.Location = New-Object Drawing.Point(230, 154)
$pauseButton.Size = New-Object Drawing.Size(180, 44)
$pauseButton.Enabled = $false
$form.Controls.Add($pauseButton)
$refreshButton = New-Object Windows.Forms.Button
$refreshButton.Text = '立即刷新'
$refreshButton.Location = New-Object Drawing.Point(425, 154)
$refreshButton.Size = New-Object Drawing.Size(145, 44)
$form.Controls.Add($refreshButton)
$logButton = New-Object Windows.Forms.Button
$logButton.Text = '打开日志目录'
$logButton.Location = New-Object Drawing.Point(585, 154)
$logButton.Size = New-Object Drawing.Size(145, 44)
$form.Controls.Add($logButton)
$weightButton = New-Object Windows.Forms.Button
$weightButton.Text = '打开权重目录'
$weightButton.Location = New-Object Drawing.Point(745, 154)
$weightButton.Size = New-Object Drawing.Size(145, 44)
$form.Controls.Add($weightButton)

$statusLabel = New-Object Windows.Forms.Label
$statusLabel.Text = '正在读取训练状态……'
$statusLabel.Font = New-Object Drawing.Font('Microsoft YaHei UI', 12, [Drawing.FontStyle]::Bold)
$statusLabel.Location = New-Object Drawing.Point(25, 219)
$statusLabel.Size = New-Object Drawing.Size(850, 32)
$statusLabel.Anchor = 'Top, Left, Right'
$form.Controls.Add($statusLabel)
$progress = New-Object Windows.Forms.ProgressBar
$progress.Location = New-Object Drawing.Point(25, 263)
$progress.Size = New-Object Drawing.Size(850, 23)
$progress.Maximum = 10000
$progress.Anchor = 'Top, Left, Right'
$form.Controls.Add($progress)

$details = New-Object Windows.Forms.TextBox
$details.Multiline = $true
$details.ReadOnly = $true
$details.ScrollBars = 'Vertical'
$details.BackColor = [Drawing.Color]::White
$details.Location = New-Object Drawing.Point(25, 302)
$details.Size = New-Object Drawing.Size(850, 277)
$details.Anchor = 'Top, Bottom, Left, Right'
$form.Controls.Add($details)
$footer = New-Object Windows.Forms.Label
$footer.Text = '自动每 2 分钟刷新；按钮操作后短暂检查状态。达到实验总步数时正常保存结束。'
$footer.Location = New-Object Drawing.Point(25, 599)
$footer.Size = New-Object Drawing.Size(850, 33)
$footer.Anchor = 'Bottom, Left, Right'
$form.Controls.Add($footer)

$timer = New-Object Windows.Forms.Timer
$timer.Interval = 120000
$pendingTimer = New-Object Windows.Forms.Timer
$pendingTimer.Interval = 2000

function Get-ControllerRunning {
    $state = Read-SharedJson $controllerPath
    if ($null -ne $state -and (Get-ProcessAlive $state.'进程PID') -and @('启动中', '运行中', '暂停请求已接收') -contains $state.'状态') { return $state }
    return $null
}

function Refresh-Control {
    try {
        $script:controllerState = Read-SharedJson $controllerPath
        $runningController = Get-ControllerRunning
        if ($null -ne $runningController -and $runningController.'状态' -eq '暂停请求已接收') {
            $script:pendingRequest = $true
            $pendingTimer.Start()
        }
        $otherTraining = $null
        foreach ($experiment in $experiments) {
            $otherStatus = Read-SharedJson (Join-Path $recordsDirectory ($experiment.Name + '\运行状态.json'))
            if ($null -ne $otherStatus -and $otherStatus.'状态' -eq '运行中' -and (Get-ProcessAlive $otherStatus.'进程PID')) {
                $otherTraining = $otherStatus
                break
            }
        }
        $launchAlive = $null -ne $script:launchProcessId -and (Get-ProcessAlive $script:launchProcessId)
        $runningName = if ($null -ne $runningController) { $runningController.'实验编号' } elseif ($null -ne $otherTraining) { $otherTraining.'实验编号' } else { $null }
        if ($null -ne $runningName) {
            for ($index = 0; $index -lt $experiments.Count; $index++) {
                if ($experiments[$index].Name -eq $runningName -and $selector.SelectedIndex -ne $index) {
                    $script:updatingSelection = $true
                    $selector.SelectedIndex = $index
                    $script:updatingSelection = $false
                }
            }
        }
        $selected = $experiments[$selector.SelectedIndex]
        $record = Get-TrainingRecord $selected.Name
        $script:activeRecord = $record
        $training = $record.Status
        $workerAlive = $null -ne $training -and $training.'状态' -eq '运行中' -and (Get-ProcessAlive $training.'进程PID')
        $isBusy = $null -ne $runningController -or $launchAlive -or $workerAlive -or $null -ne $otherTraining
        $isCurrentController = $null -ne $script:controllerState -and $script:controllerState.'实验编号' -eq $selected.Name
        $displayState = if ($null -ne $runningController) { [string]$runningController.'状态' } elseif ($launchAlive) { '启动中' } elseif ($workerAlive) { '已有训练进程运行中' } elseif ($isCurrentController) { [string]$script:controllerState.'状态' } elseif ($null -ne $training) { [string]$training.'状态' } else { '尚未开始，点击开始训练' }
        if ($isCurrentController -and -not $isBusy -and @('启动中', '运行中', '暂停请求已接收') -contains $script:controllerState.'状态') { $displayState = '进程已退出，请查看日志；续训会从已保存断点开始' }
        if ($script:pendingRequest -and $isBusy) { $displayState = '正在保存并暂停，请等待完成' }
        $step = if ($null -ne $training) { [long]$training.'实际训练步数' } else { 0 }
        $configPath = Join-Path $workspacePath ('05_实验结果\配置\' + $selected.Config)
        $config = Read-SharedJson $configPath
        $total = if ($null -ne $training) { [long]$training.'总训练步数' } else { [long]$config.'总训练步数' }
        $startButton.Enabled = -not $isBusy -and $step -lt $total
        $selector.Enabled = -not $isBusy
        $pauseButton.Enabled = $null -ne $runningController -and -not $script:pendingRequest
        $progress.Value = if ($total -gt 0) { [int][Math]::Min(10000, [Math]::Max(0, 10000.0 * $step / $total)) } else { 0 }
        $statusLabel.Text = ('{0}    |    {1:N0} / {2:N0} 步' -f $displayState, $step, $total)
        $statusLabel.ForeColor = if ($isBusy) { [Drawing.Color]::DarkGreen } else { [Drawing.Color]::DarkSlateGray }
        $processDescription = '无活动训练进程'
        $activePid = if ($null -ne $runningController) { $runningController.'进程PID' } elseif ($launchAlive) { $script:launchProcessId } elseif ($workerAlive) { $training.'进程PID' } else { $null }
        if ($null -ne $activePid) {
            $process = Get-Process -Id ([int]$activePid) -ErrorAction SilentlyContinue
            if ($null -ne $process) {
                $processDescription = 'PID {0}；当前内存 {1:F2} GiB；累计 CPU {2:F0} 秒' -f $activePid, ($process.WorkingSet64 / 1GB), $process.TotalProcessorTime.TotalSeconds
                $process.Dispose()
            }
        }
        $logPath = if ($isCurrentController) { Format-Value $script:controllerState.'日志文件' } else { '尚无本次手动训练日志' }
        $failureText = if ($isCurrentController -and $null -ne $script:controllerState.'错误') { [string]$script:controllerState.'错误' } else { '' }
        $details.Text = @(
            ('实验：' + $selected.Name)
            ('进程：' + $processDescription)
            '设备：CPU FP32；图块 128 × 128；批大小 1'
            ('最后 loss：' + (Format-Value $record.LastRow.'L1损失') + '；对应步数：' + (Format-Value $record.LastRow.'步数'))
            ('平均每步：' + (Format-Value $training.'平均每步秒') + ' 秒')
            ('验证最佳平均 PSNR：' + (Format-Value $training.'验证最佳按任务平均PSNR') + '；最后验证步数：' + (Format-Value $training.'最后验证步数'))
            ('最后断点步数：' + (Format-Value $training.'最后断点步数'))
            ('最后断点：' + (Format-Value $training.'最后断点'))
            ('断点保存时间：' + (Format-UnixLocal $training.'最后断点Unix时间'))
            ('手动训练日志：' + $logPath)
            ('状态刷新：' + (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))
            $failureText
            '暂停后再开始，会恢复模型、优化器和已保存步数。20,000 步是当前实验预算。'
        ) -join "`r`n"
        if (-not $isBusy) {
            $script:launchProcessId = $null
            $script:pendingRequest = $false
            $pendingTimer.Stop()
            if ($script:closeAfterPause) { $script:allowClose = $true; $form.Close() }
        } elseif ($null -ne $runningController -and $runningController.'状态' -eq '运行中' -and -not $script:pendingRequest) {
            $pendingTimer.Stop()
        }
    } catch {
        $startButton.Enabled = $false
        $pauseButton.Enabled = $false
        $statusLabel.Text = '状态读取暂未成功，将在下次刷新重试'
        $details.Text = $_.Exception.Message
    }
}

function Request-Pause {
    Refresh-Control
    $state = Get-ControllerRunning
    if ($null -eq $state) { throw '没有可控制的手动训练进程。请刷新状态。' }
    Write-AtomicJson $pausePath ([ordered]@{
        控制令牌 = [string]$state.'控制令牌'
        进程PID = [int]$state.'进程PID'
        实验编号 = [string]$state.'实验编号'
        请求Unix时间 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
    })
    $script:pendingRequest = $true
    $pendingTimer.Start()
    Refresh-Control
}

$startButton.Add_Click({
    try {
        Refresh-Control
        if (-not $startButton.Enabled) { return }
        if (-not [IO.File]::Exists($pythonPath)) { throw ('找不到已配置的 Python：' + $pythonPath) }
        if (-not [IO.File]::Exists($runnerPath)) { throw ('找不到手动训练入口：' + $runnerPath) }
        $selected = $experiments[$selector.SelectedIndex]
        $configPath = Join-Path $workspacePath ('05_实验结果\配置\' + $selected.Config)
        $token = [Guid]::NewGuid().ToString('N')
        $stageName = '手动训练_' + (Get-Date).ToString('yyyyMMdd_HHmmss')
        $arguments = @('-u', $runnerPath, '--配置', $configPath, '--控制令牌', $token, '--控制目录', $controlDirectory, '--实验段名', $stageName)
        $quotedArguments = @($arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
        $startInfo = New-Object Diagnostics.ProcessStartInfo
        $startInfo.FileName = $pythonPath
        $startInfo.Arguments = $quotedArguments
        $startInfo.WorkingDirectory = $workspacePath
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.EnvironmentVariables['PYTHONUTF8'] = '1'
        $process = [Diagnostics.Process]::Start($startInfo)
        $script:launchProcessId = $process.Id
        $process.Dispose()
        $script:launchToken = $token
        $script:launchExperiment = $selected.Name
        $script:pendingRequest = $false
        $pendingTimer.Start()
        Refresh-Control
    } catch { [Windows.Forms.MessageBox]::Show($_.Exception.Message, '无法开始训练', 'OK', 'Error') | Out-Null }
})
$pauseButton.Add_Click({
    try { Request-Pause } catch { [Windows.Forms.MessageBox]::Show($_.Exception.Message, '暂停请求未发送', 'OK', 'Error') | Out-Null }
})
$refreshButton.Add_Click({ Refresh-Control })
$selector.Add_SelectedIndexChanged({ if (-not $script:updatingSelection) { Refresh-Control } })
$logButton.Add_Click({
    [IO.Directory]::CreateDirectory($logDirectory) | Out-Null
    Start-Process explorer.exe -ArgumentList ('"' + $logDirectory + '"')
})
$weightButton.Add_Click({
    $path = Join-Path $weightDirectory $experiments[$selector.SelectedIndex].Name
    if (-not [IO.Directory]::Exists($path)) { $path = $weightDirectory }
    [IO.Directory]::CreateDirectory($path) | Out-Null
    Start-Process explorer.exe -ArgumentList ('"' + $path + '"')
})
$timer.Add_Tick({ Refresh-Control })
$pendingTimer.Add_Tick({ Refresh-Control })
$form.Add_Shown({ Refresh-Control; $timer.Start() })
$form.Add_FormClosing({
    param($sender, $eventArgs)
    if ($script:allowClose) { return }
    Refresh-Control
    $state = Get-ControllerRunning
    if ($null -eq $state -and $null -eq $script:launchProcessId) { return }
    $answer = [Windows.Forms.MessageBox]::Show(
        "是否保存并暂停后关闭？`r`n`r`n是：保存并暂停，然后关闭。`r`n否：只关闭窗口，训练继续运行。`r`n取消：返回控制台。",
        '训练仍在运行', [Windows.Forms.MessageBoxButtons]::YesNoCancel, [Windows.Forms.MessageBoxIcon]::Question)
    if ($answer -eq [Windows.Forms.DialogResult]::Cancel) { $eventArgs.Cancel = $true; return }
    if ($answer -eq [Windows.Forms.DialogResult]::Yes) {
        $eventArgs.Cancel = $true
        try { $script:closeAfterPause = $true; Request-Pause }
        catch { $script:closeAfterPause = $false; [Windows.Forms.MessageBox]::Show($_.Exception.Message, '无法暂停', 'OK', 'Error') | Out-Null }
    }
})

try {
    if ($预览) {
        Refresh-Control
        $previewDirectory = Join-Path $workspacePath '05_实验结果\图片\训练控制台'
        [IO.Directory]::CreateDirectory($previewDirectory) | Out-Null
        $previewPath = Join-Path $previewDirectory '界面预览.png'
        $form.ShowInTaskbar = $false
        $form.Opacity = 0
        $form.Show()
        [Windows.Forms.Application]::DoEvents()
        $form.CreateControl()
        $form.PerformLayout()
        $bitmap = New-Object Drawing.Bitmap($form.Width, $form.Height)
        try {
            $form.DrawToBitmap($bitmap, (New-Object Drawing.Rectangle(0, 0, $form.Width, $form.Height)))
            $bitmap.Save($previewPath, [Drawing.Imaging.ImageFormat]::Png)
        } finally { $bitmap.Dispose() }
        Write-Output $previewPath
    } elseif ($界面自检) {
        Refresh-Control
        [ordered]@{
            标题 = $form.Text
            选择实验 = $selector.Text
            状态 = $statusLabel.Text
            开始按钮可用 = $startButton.Enabled
            暂停按钮可用 = $pauseButton.Enabled
            实验选择可用 = $selector.Enabled
            自动刷新毫秒 = $timer.Interval
            详情 = $details.Text
        } | ConvertTo-Json -Depth 5
    } else { [Windows.Forms.Application]::Run($form) }
}
finally {
    $timer.Stop(); $timer.Dispose()
    $pendingTimer.Stop(); $pendingTimer.Dispose()
    $form.Dispose()
    $windowMutex.ReleaseMutex()
    $windowMutex.Dispose()
}
