"""依次执行B/C完整测试；每图保存，可暂停续测，不启动训练。"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

from 中文训练控制台 import atomic_json, shared_json, recorded_process_alive

ROOT = Path(__file__).absolute().parent.parent
RESULTS = Path('E:/图像复原实验资源/本机两万步模型测试')
CONTROL = RESULTS / '2026年10月18日_BC完整测试进度'
OUTPUTS = {group: RESULTS / f'2026年10月18日_{group}组20000步_完整评价' for group in ('B', 'C')}
EVALUATOR = ROOT / '运行脚本/提示层消融完整评价.py'
REPORTER = ROOT / '运行脚本/生成ABC消融测试汇报.py'


def summary():
    return {group: shared_json(path / '实时状态.json') or {'状态': '尚未开始', '已完成': 0, '目标': 804}
            for group, path in OUTPUTS.items()}


def completed(group):
    saved = shared_json(OUTPUTS[group] / '完成核验.json') or {}
    return saved.get('状态') == '完整评价已完成' and saved.get('样本数') == saved.get('目标') == 804


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--继续', action='store_true')
    args = parser.parse_args()
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock_path = CONTROL / '批次运行锁.json'
    old = shared_json(lock_path)
    if old and recorded_process_alive(old):
        raise RuntimeError('B/C完整测试批次仍在运行，拒绝重复启动')
    if old:
        lock_path.unlink()
    token = uuid.uuid4().hex
    state = {'状态': '启动中', '进程PID': os.getpid(), '开始Unix时间': time.time(),
             '控制令牌': token, '解释器': sys.executable, '当前组别': '', '子进程PID': None,
             '结果目录': {k: str(v) for k, v in OUTPUTS.items()}, '已完成总数': 0, '目标': 1608}
    with lock_path.open('x', encoding='utf-8') as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
    try:
        if args.继续:
            (CONTROL / '请求暂停.txt').unlink(missing_ok=True)
            for path in OUTPUTS.values():
                (path / '请求暂停.txt').unlink(missing_ok=True)
        elif (CONTROL / '请求暂停.txt').exists():
            raise RuntimeError('存在暂停请求；确认继续时使用--继续')
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

        def publish(status=None, **changes):
            if status:
                state['状态'] = status
            groups = summary()
            state.update(changes)
            state.update({'更新Unix时间': time.time(), '组别状态': groups,
                          '已完成总数': sum(int(row.get('已完成') or 0) for row in groups.values())})
            atomic_json(CONTROL / '批次状态.json', state)

        env = os.environ.copy()
        env.update({'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8',
                    'IR_RESOURCE_ROOT': 'E:/图像复原实验资源'})
        for group, output in OUTPUTS.items():
            if (CONTROL / '请求暂停.txt').exists():
                publish('已暂停', 当前组别=group, 子进程PID=None)
                return
            if completed(group):
                print(f'{group}组已有804项完成记录，保留结果并进行汇报核验。', flush=True)
            else:
                output.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, '-u', str(EVALUATOR), '--组别', group,
                           '--结果目录', str(output), '--线程', '8', '--数量', '0']
                if (output / '实验身份.json').exists():
                    command.append('--继续')
                log_path = output / '运行输出.log'
                with log_path.open('a', encoding='utf-8', newline='') as log:
                    child = subprocess.Popen(command, cwd=str(ROOT), env=env,
                                             stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
                    publish('进行中', 当前组别=group, 子进程PID=child.pid, 子进程开始Unix时间=time.time(),
                            实际命令=command, 当前日志=str(log_path))
                    print(f'{group}组完整测试已启动，PID={child.pid}，结果={output}', flush=True)
                    while child.poll() is None:
                        if (CONTROL / '请求暂停.txt').exists():
                            (output / '请求暂停.txt').write_text('批次暂停请求：当前图像保存后停止。', encoding='utf-8')
                            publish('正在保存并暂停')
                        else:
                            publish('进行中')
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f'{group}组评价异常退出，返回码{child.returncode}，见{log_path}')
                if not completed(group):
                    group_state = shared_json(output / '实时状态.json') or {}
                    if group_state.get('状态') == '已暂停':
                        publish('已暂停', 子进程PID=None)
                        return
                    raise RuntimeError(f'{group}组进程已退出，但未确认804项完整完成')
            if not REPORTER.is_file():
                raise FileNotFoundError(f'汇报核验脚本缺失：{REPORTER}')
            publish('正在核验结果', 当前组别=group, 子进程PID=None)
            subprocess.run([sys.executable, '-u', str(REPORTER), '--组别', group],
                           cwd=str(ROOT), env=env, check=True)
        publish('正在汇总ABC消融结果', 当前组别='', 子进程PID=None)
        subprocess.run([sys.executable, '-u', str(REPORTER), '--组别', '全部'], cwd=str(ROOT), env=env, check=True)
        publish('全部完成', 完成Unix时间=time.time(), 当前组别='', 子进程PID=None)
        print('B/C各804项完整测试及汇报核验均已完成。', flush=True)
    except BaseException:
        state.update({'状态': '异常退出', '更新Unix时间': time.time(), '错误': traceback.format_exc(), '组别状态': summary()})
        atomic_json(CONTROL / '批次状态.json', state)
        raise
    finally:
        if os.name == 'nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        old = shared_json(lock_path)
        if old and old.get('控制令牌') == token:
            lock_path.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
