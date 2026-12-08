"""用真实官方模型验证：连续六步 == 三步后退出，再恢复三步。不会启动长训练。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from 公共工具 import ROOT, RESOURCES


def same(a, b, path='root'):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise AssertionError(f'张量不完全相同：{path}')
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise AssertionError(f'键不相同：{path}')
        for key in a:
            same(a[key], b[key], f'{path}.{key}')
    elif isinstance(a, (tuple, list)):
        if type(a) != type(b) or len(a) != len(b):
            raise AssertionError(f'列表不相同：{path}')
        for index, (x, y) in enumerate(zip(a, b)):
            same(x, y, f'{path}[{index}]')
    elif a != b:
        raise AssertionError(f'值不完全相同：{path}: {a} != {b}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--配置', required=True, help='已有正式配置；只复制并创建独立验证实验')
    args = parser.parse_args()
    source_cfg = json.loads(Path(args.配置).read_text(encoding='utf-8-sig'))
    nonce = str(time.time_ns())
    base = ROOT / '05_实验结果/配置/续训自检'
    base.mkdir(parents=True, exist_ok=True)
    names, paths = [], []
    for label in ['连续六步', '三步再三步']:
        cfg = dict(source_cfg)
        exp = f'独立验证_{label}_{nonce}'
        cfg.update({'实验编号': exp, '图块': 32, '批大小': 1, '总训练步数': 6,
                    '预热步数': 2, '保存间隔': 2, '验证间隔': 3, '验证裁剪': 32})
        path = base / f'{exp}.json'
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
        names.append(exp)
        paths.append(path)
    command = [sys.executable, '-u', str(ROOT / '运行脚本/正式分段训练.py'), '--配置']
    began = time.perf_counter()
    for path, steps in [(paths[0], 6), (paths[1], 3), (paths[1], 3)]:
        subprocess.run(command + [str(path), '--本段步数', str(steps)], cwd=ROOT, check=True)
    checkpoints = [RESOURCES / '模型权重/正式分段训练' / name / '最新断点.pth' for name in names]
    left = torch.load(checkpoints[0], map_location='cpu', weights_only=True)
    right = torch.load(checkpoints[1], map_location='cpu', weights_only=True)
    for field in ['state_dict', 'optimizer_state', 'global_step', '最佳验证PSNR',
                  '最后验证步数', '已见原始索引', 'CPU随机状态']:
        same(left[field], right[field], field)
    logs = []
    for name in names:
        with (ROOT / '05_实验结果/记录' / name / '训练日志.csv').open(encoding='utf-8-sig', newline='') as f:
            logs.append([{k: v for k, v in r.items() if k != '耗时秒'} for r in csv.DictReader(f)])
    same(logs[0], logs[1], '训练顺序与逐步损失')
    result = {'状态': 'PASS', '结论': '完整官方模型连续六步与退出重启后的三加三步：参数、AdamW、随机状态、采样、逐步损失均完全一致',
              '实验编号': names, '最新断点': [str(p) for p in checkpoints],
              '耗时秒': time.perf_counter()-began, '范围': '32图块、6步、实际模型；不代表充分训练或论文复现'}
    report = ROOT / '05_实验结果/记录/正式续训验证结果.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
