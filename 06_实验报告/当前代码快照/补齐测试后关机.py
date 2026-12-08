"""按用户授权补齐完整测试，持久保存结果后关机。可独立于聊天继续运行。"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / '运行日志/补齐完整测试'
STATE = LOGS / '执行状态.json'
PYTHON = Path('E:/图像复原实验资源/本地环境/Scripts/python.exe')
JOBS = [
    ('去噪噪声15与50', '官方预训练_去噪_完整图像_68张_补齐噪声15与50',
     ['--任务', '去噪', '--噪声', '15', '50', '--实验后缀', '补齐噪声15与50'], 136, 2100),
    ('去雨100张全集', '官方预训练_去雨_完整图像_100张_全集补齐',
     ['--任务', '去雨', '--实验后缀', '全集补齐'], 100, 3600),
    ('去雾500张全集', '官方预训练_去雾_完整图像_500张_全集补齐',
     ['--任务', '去雾', '--实验后缀', '全集补齐'], 500, 10800),
]


def now():
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.临时.json')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def completed(exp, expected):
    base = ROOT / '05_实验结果/记录' / exp
    try:
        state = json.loads((base / '运行状态.json').read_text(encoding='utf-8'))
        meta = json.loads((base / '运行元数据.json').read_text(encoding='utf-8'))
        return state.get('状态') == meta.get('状态') == '已完成' and state.get('评价次数') == expected
    except (OSError, ValueError):
        return False


def battery_low():
    class Power(ctypes.Structure):
        _fields_ = [('ACLineStatus', ctypes.c_byte), ('BatteryFlag', ctypes.c_byte),
                    ('BatteryLifePercent', ctypes.c_ubyte), ('SystemStatusFlag', ctypes.c_byte),
                    ('BatteryLifeTime', ctypes.c_ulong), ('BatteryFullLifeTime', ctypes.c_ulong)]
    power = Power()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power))) and power.ACLineStatus == 0 and power.BatteryLifePercent <= 12


def execute(command, logname, timeout):
    with (LOGS / (logname + '.log')).open('a', encoding='utf-8') as log:
        log.write(f'\n[{now()}] 命令：{subprocess.list2cmdline(command)}\n')
        log.flush()
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log,
                                 env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'PYTHONUTF8': '1'},
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        started = time.monotonic()
        while child.poll() is None:
            if time.monotonic() - started > timeout or battery_low():
                subprocess.run(['taskkill', '/PID', str(child.pid), '/T', '/F'],
                               capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
                child.wait(timeout=30)
                raise RuntimeError('本项运行超时或电量不足；已保存逐图断点')
            time.sleep(2)
        if child.returncode:
            raise RuntimeError(f'{logname}退出码={child.returncode}，见对应日志')


def wait_previous(pids):
    handles = []
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    for pid in pids:
        handle = kernel.OpenProcess(0x100000, False, pid)
        if handle:
            handles.append(handle)
    try:
        start = time.monotonic()
        while any(kernel.WaitForSingleObject(h, 0) == 0x102 for h in handles):
            if time.monotonic() - start > 2100 or battery_low():
                raise RuntimeError('先前去噪进程超时或电量不足，停止本次接续')
            time.sleep(2)
    finally:
        for h in handles:
            kernel.CloseHandle(h)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--等待进程', nargs='*', type=int, default=[])
    parser.add_argument('--检查', action='store_true', help='只检查任务定义，不运行、不关机')
    args = parser.parse_args()
    if not PYTHON.exists() or not (ROOT / '运行脚本/本机预训练测试.py').exists():
        raise FileNotFoundError('解释器或评价脚本缺失')
    if args.检查:
        print(json.dumps({'状态': '检查通过', '工作目录': str(ROOT),
                          '任务': [j[0] for j in JOBS], '关机': '仅正常运行模式执行'}, ensure_ascii=False))
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    status = {'开始时间': now(), '状态': '正在执行', '后台进程': os.getpid(),
              '用户授权': '能完成就继续，不能完成或者完成了就直接把电脑关机',
              '结果': [], '关机': '完成计算与保存后执行'}
    save(STATE, status)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if args.等待进程:
            status['当前任务'] = '等待已启动的去噪完整测试'
            save(STATE, status)
            wait_previous(args.等待进程)
        for name, exp, extra, expected, timeout in JOBS:
            status['当前任务'] = name
            save(STATE, status)
            error = None
            for attempt in range(2):
                if completed(exp, expected):
                    error = None
                    break
                try:
                    execute([str(PYTHON), str(ROOT / '运行脚本/本机预训练测试.py'),
                             '--数量', '0', '--裁剪', '0', '--线程', '8', '--断点继续', *extra], name, timeout)
                    if not completed(exp, expected):
                        raise RuntimeError('运行结束但完整评价数量未通过检查')
                    error = None
                    break
                except Exception as exc:
                    error = str(exc)
                    if battery_low():
                        break
            status['结果'].append({'任务': name, '状态': '失败' if error else '已完成',
                                   '错误': error, '实验目录': exp, '期望评价次数': expected})
            save(STATE, status)
            if battery_low():
                raise RuntimeError('未接电且剩余电量不高于12%，保存后关机')
    except Exception as exc:
        status['中断原因'] = str(exc)
    finally:
        status['状态'] = '计算结束，正在汇总保存'
        save(STATE, status)
        try:
            execute([str(PYTHON), str(ROOT / '运行脚本/汇总实验结果.py')], '汇总报告', 240)
        except Exception as exc:
            status['报告错误'] = str(exc)
        report = ROOT / '06_实验报告/关机前执行结果.md'
        lines = ['# 关机前执行结果', '', f'结束时间：{now()}（北京时间）。', '',
                 '本次按你的要求继续执行本机完整测试，保存结果后关机。', '',
                 '| 任务 | 结果 | 说明 |', '|---|---|---|']
        for entry in status['结果']:
            lines.append(f"| {entry['任务']} | {entry['状态']} | {entry['错误'] or entry['实验目录']} |")
        for key in ['中断原因', '报告错误']:
            if status.get(key):
                lines.extend(['', f'{key}：{status[key]}'])
        lines.extend(['', '完整指标、复原图片及源码快照保存在“05_实验结果”；未完成的测试保留逐图断点。', '',
                      '剩余数据来源核验、充分训练和提交步骤见“剩余任务怎么完成.md”。GPU 正式训练尚未完成，未购买或启动云端算力。', '',
                      '关机命令不使用强制关闭参数。若系统因未保存的应用阻止关机，此文件不能证明机器已断电。'])
        report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        checklist = ROOT / '06_实验报告/三天执行清单.md'
        checklist_lines = ['\n\n## 2026-10-08 完整测试接续结果\n']
        for entry in status['结果']:
            mark = 'x' if entry['状态'] == '已完成' else ' '
            checklist_lines.append(f"- [{mark}] {entry['任务']}：{entry['状态']}。")
        if status.get('中断原因'):
            checklist_lines.append('中断原因：' + status['中断原因'])
        checklist_lines.append('实际指标见“本机实际完成情况.md”，剩余正式训练与数据来源核验见“剩余任务怎么完成.md”。')
        with checklist.open('a', encoding='utf-8') as f:
            f.write('\n'.join(checklist_lines) + '\n')
        snapshots = ROOT / '06_实验报告/当前代码快照'
        snapshots.mkdir(parents=True, exist_ok=True)
        for source in (ROOT / '运行脚本').glob('*.py'):
            (snapshots / source.name).write_bytes(source.read_bytes())
        status['结束时间'] = now()
        status['状态'] = '结果已保存，准备关机'
        save(STATE, status)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        # 给写入和本地用户界面留出时间；只在当前这一轮任务结束后执行一次。
        time.sleep(10)
        result = subprocess.run(['shutdown.exe', '/s', '/t', '0'], capture_output=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        status['关机命令退出码'] = result.returncode
        status['关机命令输出'] = (result.stdout + result.stderr).decode('mbcs', errors='replace')
        status['关机'] = '已发出关机命令' if result.returncode == 0 else '关机命令失败'
        save(STATE, status)


if __name__ == '__main__':
    main()
