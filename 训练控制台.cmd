@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo 图像复原实验：中文手动训练控制台
echo 本启动器直接执行普通 Python 源码。打开窗口不会自动训练。
if not exist "%~dp0Anaconda环境\envs\图像复原训练\python.exe" (
    echo 找不到已配置的 Anaconda Python，请检查“Anaconda环境”目录。
    pause
    exit /b 1
)
"%~dp0Anaconda环境\envs\图像复原训练\python.exe" "%~dp0运行脚本\中文训练控制台.py" %*
if errorlevel 1 (
    echo 控制台未能正常启动，请保留上方报错信息。
    pause
    exit /b 1
)
endlocal
