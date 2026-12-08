"""只分析已有训练/验证日志，生成完成核查与曲线；不启动训练或测试推理。"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

# 直接调用Anaconda解释器时，为绘图依赖显式加载本环境的DLL；仅影响本分析进程。
_dll_handles = []
_library_bin = Path(sys.prefix) / 'Library/bin'
if os.name == 'nt' and _library_bin.is_dir():
    os.environ['PATH'] = str(_library_bin) + os.pathsep + os.environ.get('PATH', '')
    _dll_handles.append(os.add_dll_directory(str(_library_bin)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / '05_实验结果/记录'
EXP = RECORDS / '正式训练_A_全部提示'
OUTPUT = RECORDS / '两万步完成核查'
FIGURES = ROOT / '05_实验结果/图片/两万步完成核查'
TASKS = ('去噪', '去雨', '去雾')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def beijing(stamp):
    return dt.datetime.fromtimestamp(stamp, dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    originals = [EXP / '训练日志.csv', EXP / '运行状态.json', EXP / '运行元数据.json',
                 RECORDS / '手动训练控制/手动控制状态.json']
    before = {str(p): digest(p) for p in originals}
    rows = read_csv(EXP / '训练日志.csv')
    status = read_json(EXP / '运行状态.json')
    cfg = read_json(ROOT / '05_实验结果/配置/正式训练_A_全部提示.json')
    manifest = read_json(ROOT / cfg['数据清单'])
    steps = [int(r['步数']) for r in rows]
    validations = []
    details = []
    for directory in sorted(EXP.glob('独立验证_步数*')):
        summary = read_csv(directory / '汇总指标.csv')
        info = read_json(directory / '验证说明.json')
        step = int(info['步数'])
        point = {'步数': step, '按任务平均PSNR': float(info['按任务平均PSNR'])}
        for row in summary:
            task = row['任务']
            item = {'步数': step, '任务': task, '样本数': int(row['样本数'])}
            for key in ('输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM'):
                item[key] = float(row[key])
                point[task + key] = item[key]
            details.append(item)
        validations.append(point)
    best = max(validations, key=lambda p: p['按任务平均PSNR'])
    last = validations[-1]
    first = validations[0]
    sampled = Counter(r['任务'] for r in rows)
    task_results = []
    for task in TASKS:
        task_rows = [r for r in rows if r['任务'] == task]
        indices = [int(i) for r in task_rows for i in r['训练索引'].split(';')]
        available = len(manifest['训练'][task])
        task_results.append({
            '任务': task, '训练清单样本数': available, '实际优化步数': sampled[task],
            '实际使用图块数': len(indices), '覆盖原始样本数': len(set(indices)),
            '覆盖比例': len(set(indices)) / available,
            '索引均有效': all(0 <= index < available for index in indices),
            '平均每原始样本取图块次数': len(indices) / available,
            '前1000步区间本任务平均L1': float(np.mean([float(r['L1损失']) for r in task_rows if int(r['步数']) <= 1000])),
            '最后1000步区间本任务平均L1': float(np.mean([float(r['L1损失']) for r in task_rows if int(r['步数']) > 19000])),
            '验证唯一清晰图数': len({r['清晰图'] for r in manifest['验证'] if r['任务'] == task}),
            '每轮验证评价次数': sum(r['任务'] == task for r in manifest['验证']),
            '首次验证PSNR': first[task + '复原PSNR'],
            '最佳综合权重该任务PSNR': best[task + '复原PSNR'],
            '最终权重该任务PSNR': last[task + '复原PSNR'],
            '最终权重该任务SSIM': last[task + '复原SSIM'],
            '最终输入PSNR': last[task + '输入PSNR'],
            '最终相对输入PSNR提升': last[task + '复原PSNR'] - last[task + '输入PSNR'],
        })
    noise_counts = Counter(int(r['噪声']) for r in rows if r['任务'] == '去噪')
    checks = {
        '日志完整连续1至20000且无重复': steps == list(range(1, 20001)),
        '全部损失有限': all(math.isfinite(float(r['L1损失'])) for r in rows),
        '全部步耗时正数': all(float(r['耗时秒']) > 0 for r in rows),
        '任务轮换符合三任务顺序': all(r['任务'] == TASKS[(int(r['步数']) - 1) % 3] for r in rows),
        '全部训练清单样本已覆盖': all(r['覆盖比例'] == 1 and r['索引均有效'] for r in task_results),
        '40轮验证每500步完整': [p['步数'] for p in validations] == list(range(500, 20001, 500)),
        '每轮验证任务及评价数正确': all(len([r for r in details if r['步数'] == p['步数']]) == 3 and
                                        sum(r['样本数'] for r in details if r['步数'] == p['步数']) == 20
                                        for p in validations),
        '最终正式状态为预算训练结束': status['状态'] == '预算训练结束' and status['实际训练步数'] == 20000,
    }
    near = [p for p in validations if p['步数'] >= 15000]
    short = []
    for name in ('A_全部提示', 'B_仅深层提示', 'C_仅浅层提示', '五任务_短程验证', 'CDD11_十一类混合退化验证'):
        path = RECORDS / name / '运行元数据.json'
        if path.exists():
            meta = read_json(path)
            short.append({'实验编号': name, '元数据': meta})
    test_results = [p.name for p in RECORDS.glob('自训练_正式训练_A_全部提示*')]
    all_seconds = sum(float(r['耗时秒']) for r in rows)
    result = {
        '核查日期': '2026-10-12', '日志与验证检查': checks,
        '状态': 'PASS' if all(checks.values()) else '需检查',
        '正式实验': cfg['实验编号'], '实际训练步数': len(rows), '配置': cfg,
        '训练步耗时合计小时': all_seconds / 3600,
        '训练步平均耗时秒': all_seconds / len(rows),
        '最后保存北京时间': beijing(status['最后断点Unix时间']),
        '任务训练与成果': task_results, '去噪各强度训练次数': dict(noise_counts),
        '验证独立清晰场景数': len({(r['任务'], r['清晰图']) for r in manifest['验证']}),
        '每轮验证评价次数': len(manifest['验证']), '验证轮数': len(validations),
        '首次验证': first, '最佳综合验证': best, '最终验证': last,
        '15000步后验证均值最小': min(p['按任务平均PSNR'] for p in near),
        '15000步后验证均值最大': max(p['按任务平均PSNR'] for p in near),
        '15000至20000验证均值变化': last['按任务平均PSNR'] - near[0]['按任务平均PSNR'],
        '最终较最佳验证均值变化': last['按任务平均PSNR'] - best['按任务平均PSNR'],
        '全验证曲线': validations,
        '正式B状态文件存在': (RECORDS / '正式训练_B_仅深层提示/运行状态.json').exists(),
        '正式C状态文件存在': (RECORDS / '正式训练_C_仅浅层提示/运行状态.json').exists(),
        'A正式自训练独立测试记录': test_results,
        '短程历史实验': short,
        '范围说明': '2万次为A单组优化步数，batch1，每步一个128图块；非2万轮完整数据遍历。独立验证为12个清晰场景、20次评价，中心裁剪128；不是正式测试全集结果。最佳按三个任务PSNR等权平均选出，不是每个任务单独最佳。',
    }
    after = {str(p): digest(p) for p in originals}
    result['原训练文件前后哈希一致'] = before == after
    result['原训练文件SHA256'] = after
    (OUTPUT / '训练与验证分析.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUTPUT / '全部验证曲线.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(validations[0]))
        writer.writeheader()
        writer.writerows(validations)

    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.size'] = 10
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), constrained_layout=True)
    colors = {'去噪': '#2563a6', '去雨': '#14945f', '去雾': '#c55b32'}
    for task in TASKS:
        group = [r for r in rows if r['任务'] == task]
        loss = np.array([float(r['L1损失']) for r in group])
        window = 120
        smooth = np.convolve(loss, np.ones(window) / window, mode='valid')
        axes[0, 0].plot([int(r['步数']) for r in group][window - 1:], smooth,
                        label=task, color=colors[task], linewidth=1.3)
        x = [p['步数'] for p in validations]
        axes[0, 1].plot(x, [p[task + '复原PSNR'] for p in validations], label=task, color=colors[task])
        axes[1, 1].plot(x, [p[task + '复原SSIM'] for p in validations], label=task, color=colors[task])
    axes[0, 0].set(title='训练损失：各任务120次滑动均值', ylabel='L1 损失')
    axes[0, 1].set(title='独立验证：各任务 PSNR', ylabel='PSNR（dB）')
    axes[1, 1].set(title='独立验证：各任务 SSIM', ylabel='SSIM')
    axes[1, 0].plot([p['步数'] for p in validations], [p['按任务平均PSNR'] for p in validations], color='#7353a3')
    axes[1, 0].scatter([best['步数']], [best['按任务平均PSNR']], color='#c55b32', zorder=4)
    axes[1, 0].annotate(f"最佳 {best['步数']}步 / {best['按任务平均PSNR']:.3f} dB",
                        xy=(best['步数'], best['按任务平均PSNR']), xytext=(6500, best['按任务平均PSNR'] - .65),
                        arrowprops={'arrowstyle': '->', 'color': '#555555'})
    axes[1, 0].set(title='三个任务等权平均 PSNR：用于选权重', ylabel='PSNR（dB）')
    for ax in axes.flat:
        ax.set_xlabel('累计优化步数')
        ax.grid(alpha=.22)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        ax.legend(loc='best')
    fig.suptitle('A组全部提示层：20000步训练与验证成果\n独立验证仅12个清晰场景、20次评价、128×128裁剪；正式测试全集尚未评价', fontsize=14)
    fig.savefig(FIGURES / '训练与验证曲线.png', dpi=165)
    plt.close(fig)
    concise = {k: v for k, v in result.items() if k not in ('全验证曲线', '短程历史实验', '原训练文件SHA256')}
    print(json.dumps(concise, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
