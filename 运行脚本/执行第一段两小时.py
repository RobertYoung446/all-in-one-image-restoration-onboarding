"""本次只执行第一段的剩余时间，保存后退出；不启动下一段、不关机。"""
import argparse
import ctypes
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '05_实验结果/记录/两小时分段任务/第一段_执行状态.json'
CFG = ROOT / '05_实验结果/配置/正式训练_A_全部提示.json'
PROGRESS = ROOT / '05_实验结果/记录/正式训练_A_全部提示/运行状态.json'
LOGS = ROOT / '运行日志/两小时分段任务'


def read_json_shared(path):
    """允许Windows替换正在读取的文件；读取句柄立即关闭。"""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(fd, 'rb') as f:
        return json.loads(f.read().decode('utf-8-sig'))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.临时.json')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in (5, 32, 33) or attempt == 8:
                raise
            time.sleep(min(0.05 * 2 ** attempt, 0.8))


def memory(pid):
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('fault', ctypes.c_ulong)] + [
            (n, ctypes.c_size_t) for n in ['peak', 'current', 'peakpaged', 'paged',
                                          'peaknonpaged', 'nonpaged', 'pagefile', 'peakpagefile']]
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    handle = kernel.OpenProcess(0x410, False, pid)
    if not handle:
        return None
    try:
        data = Counters()
        data.cb = ctypes.sizeof(data)
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(data), data.cb):
            return {'进程当前工作集GiB': data.current / 1024**3,
                    '进程峰值工作集GiB': data.peak / 1024**3}
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--解释器', required=True)
    args = parser.parse_args()
    status = read_json_shared(STATE)
    deadline = float(status['截止Unix'])
    if time.time() >= deadline - 120:
        raise RuntimeError('第一段时间已不足，保留准备材料，不启动新训练')
    LOGS.mkdir(parents=True, exist_ok=True)
    previous = status.get('最终训练进度') or status.get('当前训练进度') or {}
    status.setdefault('第一段起始训练步数', 0)
    if status.get('结束Unix') is not None:
        status.setdefault('执行尝试历史', []).append({
            '状态': status.get('状态'), '退出码': status.get('训练退出码'),
            '结束Unix': status.get('结束Unix'), '实际训练步数': previous.get('实际训练步数'),
            '停止原因': previous.get('结束原因') or status.get('错误'),
            '最后断点': previous.get('最后断点')})
    for key in ('结束Unix', '训练退出码', '最终训练进度', '错误'):
        status.pop(key, None)
    status['恢复起始步数'] = previous.get('实际训练步数', 0)
    status['本次启动Unix'] = time.time()
    status['IO修复'] = 'Windows共享Delete读取及原子替换有限重试；训练/配置/采样未改'
    status.update({'状态': '训练启动中', '后台管理进程': os.getpid(),
                   '解释器': args.解释器, '配置': str(CFG), '训练状态文件': str(PROGRESS)})
    save(STATE, status)
    command = [args.解释器, '-u', str(ROOT / '运行脚本/安全续训入口.py'),
               '--配置', str(CFG), '--截止时间', str(deadline - 45), '--实验段名', '第一段']
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with (LOGS / '第一段_训练输出.log').open('a', encoding='utf-8') as log:
            status['实际启动命令'] = subprocess.list2cmdline(command)
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'},
                creationflags=subprocess.CREATE_NO_WINDOW)
            status['启动进程'] = child.pid
            status['状态'] = '正在训练A组'
            save(STATE, status)
            updated = 0.0
            while child.poll() is None:
                if time.monotonic() - updated > 15:
                    try:
                        progress = read_json_shared(PROGRESS)
                        status['当前训练进度'] = progress
                        status['第一段累计训练步数'] = progress['实际训练步数'] - status['第一段起始训练步数']
                        mem = memory(progress['进程PID'])
                        if mem:
                            status['实测训练内存'] = mem
                    except (OSError, ValueError, KeyError):
                        pass
                    status['更新Unix'] = time.time()
                    save(STATE, status)
                    updated = time.monotonic()
                # 截止由训练循环自身负责，允许最后一个步骤与断点落盘。
                time.sleep(2)
            status['训练退出码'] = child.returncode
        try:
            status['最终训练进度'] = read_json_shared(PROGRESS)
            status['第一段累计训练步数'] = status['最终训练进度']['实际训练步数'] - status['第一段起始训练步数']
        except (OSError, ValueError):
            status['最终训练进度'] = None
        status['状态'] = '第一段结束，已暂停' if child.returncode == 0 else '第一段训练失败，请查看日志'
    except Exception as exc:
        status['状态'] = '第一段执行异常'
        status['错误'] = str(exc)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        status['结束Unix'] = time.time()
        save(STATE, status)
        p = status.get('最终训练进度') or status.get('当前训练进度') or {}
        ended = datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
        lines = ['# 第一段两小时执行结果', '', f'结束时间：{ended}（北京时间）。', '',
                 f'状态：{status["状态"]}。', '',
                 f'实际训练步数：{p.get("实际训练步数", "尚未产生")}；第一段累计步数：{status.get("第一段累计训练步数", "尚未产生")}；本次恢复后步数：{p.get("本段实际训练步数", "尚未产生")}。',
                 f'最近断点：{p.get("最后断点", "查看日志")}。', '',
                 '本次只执行第一段，结束后保存并暂停，没有自动进入下一段或关机。', '',
                 '当前是完整模型的有限预算训练，不能仅凭本段结束宣称充分收敛。', '',
                 '后续安排见“两小时分段执行计划.md”；逐任务覆盖量、验证指标和暂停原因见对应实验的“运行状态.json”。']
        if status.get('执行尝试历史'):
            lines += ['', '中途停止与恢复：']
            for item in status['执行尝试历史']:
                lines += [f'- 步数{item.get("实际训练步数")}：{item.get("状态")}；原因：{item.get("停止原因")}。']
            lines += ['- 已保留第471步故障前权重备份，续训保持原始截止时间。']
        if status.get('错误'):
            lines += ['', '错误：' + status['错误']]
        report = ROOT / '06_实验报告/第一段两小时执行结果.md'
        report.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
