"""使用独立 32 图块实验验证手动暂停和严格恢复，绝不启动正式 A/B/C 组。"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from 手动训练入口 import ROOT, atomic_json, read_shared_json, sha256


def wait_for(child, state_path, predicate, seconds=90):
    began = time.monotonic()
    while time.monotonic() - began < seconds:
        try:
            record = read_shared_json(state_path)
        except (OSError, ValueError):
            record = {}
        if record.get('进程PID') == child.pid and predicate(record):
            return record
        if child.poll() is not None:
            raise RuntimeError(f'自检子进程提前结束 {child.returncode}：{record}')
        time.sleep(0.1)
    raise RuntimeError(f'等待自检进度超时，PID={child.pid}；不硬杀进程')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--配置', required=True)
    args = parser.parse_args()
    base_cfg = read_shared_json(args.配置)
    nonce = str(time.time_ns())
    config_dir = ROOT / '05_实验结果/配置/手动控制自检' / nonce
    control_root = ROOT / '05_实验结果/记录/手动控制自检' / nonce
    config_dir.mkdir(parents=True, exist_ok=True)
    control_root.mkdir(parents=True, exist_ok=True)
    checks = []
    processes = []
    paths = {}
    exps = {}
    watched = [ROOT / '运行脚本' / x for x in ['正式分段训练.py', '公共工具.py']]
    watched.append(ROOT / '04_PromptIR实验/官方源码/net/model.py')
    watched.append(Path(args.配置).resolve())
    originals = {str(p): sha256(p) for p in watched}
    for label in ['加载即暂停', '暂停再恢复', '连续对照']:
        cfg = dict(base_cfg)
        exp = f'手动控制自检_{label}_{nonce}'
        cfg.update({'实验编号': exp, '图块': 32, '批大小': 1, '总训练步数': 100,
                    '预热步数': 2, '保存间隔': 100, '验证间隔': 1000, '验证裁剪': 32})
        path = config_dir / f'{label}.json'
        atomic_json(path, cfg)
        paths[label] = path
        exps[label] = exp

    def start(label, token, segment):
        directory = control_root / label
        directory.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-u', str(ROOT / '运行脚本/手动训练入口.py'),
               '--配置', str(paths[label]), '--控制令牌', token,
               '--控制目录', str(directory), '--实验段名', segment]
        child = subprocess.Popen(cmd, cwd=ROOT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        processes.append((child, directory, token, exps[label]))
        return child, directory / '手动控制状态.json'

    def pause(directory, token, child, exp):
        atomic_json(directory / '暂停请求.json', {
            '控制令牌': token, '进程PID': child.pid, '实验编号': exp,
            '请求Unix时间': time.time()})

    def finish(child, state):
        child.wait(timeout=90)
        record = read_shared_json(state)
        assert child.returncode == 0, record
        assert record['状态'] == '暂停已保存', record
        assert record['实际训练步数'] == record['最后断点步数'], record
        return record

    try:
        token = uuid.uuid4().hex
        early, early_state = start('加载即暂停', token, '自检_加载即暂停')
        begin = wait_for(early, early_state, lambda r: r.get('状态') == '启动中')
        pause(early_state.parent, token, early, exps['加载即暂停'])
        ended = finish(early, early_state)
        assert ended['实际训练步数'] == 0, ended
        checks.append({'检查': '加载期间暂停请求在原 stop 回调注册后生效，0 步安全保存退出',
                       '结果': 'PASS', '终态': ended})

        token = uuid.uuid4().hex
        first, state = start('暂停再恢复', token, '自检_第一轮')
        wait_for(first, state, lambda r: (r.get('实际训练步数') or 0) >= 2)
        pause(state.parent, '错误令牌', first, exps['暂停再恢复'])
        before = read_shared_json(state).get('实际训练步数') or 0
        advanced = wait_for(first, state, lambda r: (r.get('实际训练步数') or 0) >= before + 2)
        assert advanced['暂停请求Unix时间'] is None, advanced
        # 防止覆盖活动控制令牌：第二实例应由控制目录独占锁拒绝。
        duplicate = subprocess.run(
            [sys.executable, str(ROOT / '运行脚本/手动训练入口.py'),
             '--配置', str(paths['暂停再恢复']), '--控制令牌', uuid.uuid4().hex,
             '--控制目录', str(state.parent), '--实验段名', '自检_重复启动'],
            cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace',
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        assert duplicate.returncode != 0, '重复启动未拒绝'
        assert read_shared_json(state)['控制令牌'] == token, '重复启动覆盖了原进程令牌'
        pause(state.parent, token, first, exps['暂停再恢复'])
        ended1 = finish(first, state)
        step1 = ended1['实际训练步数']
        checks.append({'检查': '错令牌请求忽略、真实训练继续、重复启动拒绝且令牌不被覆盖、匹配请求暂停保存',
                       '结果': 'PASS', '暂停步数': step1})

        token2 = uuid.uuid4().hex
        second, state2 = start('暂停再恢复', token2, '自检_第二轮')
        resumed = wait_for(second, state2, lambda r: (r.get('实际训练步数') or 0) >= step1 + 2)
        assert resumed['暂停请求Unix时间'] is None, '旧请求影响新令牌进程'
        pause(state2.parent, token2, second, exps['暂停再恢复'])
        ended2 = finish(second, state2)
        step2 = ended2['实际训练步数']
        checks.append({'检查': '新进程从同一断点恢复并增加真实步骤，旧请求不生效，再次手动暂停保存',
                       '结果': 'PASS', '恢复前步数': step1, '恢复后步数': step2})

        from 公共工具 import RESOURCES
        import torch
        from 验证正式续训 import same
        checkpoints = {label: RESOURCES / '模型权重/正式分段训练' / exp / '最新断点.pth'
                       for label, exp in exps.items()}
        baseline = subprocess.run(
            [sys.executable, str(ROOT / '运行脚本/安全续训入口.py'),
             '--配置', str(paths['连续对照']), '--实验段名', '自检_连续对照',
             '--本段步数', str(step2)], cwd=ROOT, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        left = torch.load(checkpoints['连续对照'], map_location='cpu', weights_only=True)
        right = torch.load(checkpoints['暂停再恢复'], map_location='cpu', weights_only=True)
        for field in ['state_dict', 'optimizer_state', 'global_step', '最佳验证PSNR',
                      '最后验证步数', '已见原始索引', 'CPU随机状态']:
            same(left[field], right[field], field)
        logs = []
        for label in ['连续对照', '暂停再恢复']:
            with (ROOT / '05_实验结果/记录' / exps[label] / '训练日志.csv').open(
                    encoding='utf-8-sig', newline='') as f:
                logs.append([{k: v for k, v in row.items() if k != '耗时秒'}
                             for row in csv.DictReader(f)])
        same(logs[0], logs[1], '逐步采样、loss、学习率')
        assert len(logs[1]) == step2
        assert int(logs[1][-1]['步数']) == right['global_step']
        assert originals == {str(p): sha256(p) for p in watched}
        checks.append({'检查': '手动暂停恢复与原入口连续训练：完整模型、AdamW、RNG、采样、逐步 loss 完全相同；CSV 尾与断点一致',
                       '结果': 'PASS', '对照真实步数': step2})
        report = {'状态': 'PASS', '检查': checks, '正式文件SHA256': originals,
                  '入口SHA256': sha256(ROOT / '运行脚本/手动训练入口.py'),
                  '实验配置目录': str(config_dir), '控制记录目录': str(control_root),
                  '独立实验编号': exps, '最新断点': {k: str(v) for k, v in checkpoints.items()},
                  '测试完成Unix时间': time.time(),
                  '范围': '独立32图块短自检，无时间截止；未启动或改写正式A/B/C训练与断点'}
        atomic_json(ROOT / '05_实验结果/记录/手动控制自检结果.json', report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    finally:
        # 若自检失败，优先同样的安全暂停；绝不 kill 正式训练或自检进程。
        for child, directory, token, exp in processes:
            if child.poll() is None:
                pause(directory, token, child, exp)
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    print(f'自检进程仍在安全保存，PID={child.pid}，控制目录={directory}', file=sys.stderr)


if __name__ == '__main__':
    main()
