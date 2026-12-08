"""只读核验三组正式训练、断点与验证；仅在独立核查目录写报告，不启动训练或推理。"""
from __future__ import annotations

import csv
import datetime as dt
import gc
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).absolute().parent.parent
RESOURCE = Path('E:/图像复原实验资源')
OUTPUT = ROOT / '05_实验结果/记录/2026年10月18日_ABC完成核查'
EXPERIMENTS = [('A', '正式训练_A_全部提示', [1, 2, 3]),
               ('B', '正式训练_B_仅深层提示', [3]),
               ('C', '正式训练_C_仅浅层提示', [1])]
ZONE = dt.timezone(dt.timedelta(hours=8))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint(path, cfg, identity, expected_step=None):
    # 同一文件句柄求哈希并安全加载，避免将不同版本的权重混为同一证据。
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        stream.seek(0)
        state = torch.load(stream, map_location='cpu', weights_only=True)
    step = int(state['global_step'])
    ensure(expected_step is None or step == expected_step, f'{path}: 步数不符')
    ensure(state['累计训练步数'] == step, f'{path}: 累计步数不符')
    ensure(state['配置'] == cfg and state['身份校验'] == identity, f'{path}: 训练身份不符')
    tensors = state['state_dict']
    ensure(bool(tensors), f'{path}: 无模型张量')
    for key, tensor in tensors.items():
        ensure(torch.isfinite(tensor).all().item(), f'{path}: 模型非有限张量 {key}')
    optimizer = state['optimizer_state']
    ensure(bool(optimizer['state']) and bool(optimizer['param_groups']), f'{path}: 缺少优化器状态')
    optimizer_steps = set()
    for key, values in optimizer['state'].items():
        ensure('step' in values and 'exp_avg' in values and 'exp_avg_sq' in values,
               f'{path}: AdamW状态不完整 {key}')
        for value in values.values():
            if torch.is_tensor(value):
                ensure(torch.isfinite(value).all().item(), f'{path}: 优化器含非有限值')
        value = values['step']
        optimizer_steps.add(int(value.item() if torch.is_tensor(value) else value))
    ensure(optimizer_steps == {step}, f'{path}: 优化器更新步数不符 {optimizer_steps}')
    ensure(torch.is_tensor(state['CPU随机状态']) and state['CPU随机状态'].numel() > 0,
           f'{path}: 缺少CPU随机状态')
    result = {'路径': str(path), '字节': path.stat().st_size, 'SHA256': digest.hexdigest(),
              '步数': step, '模型张量数': len(tensors), '模型张量元素数': sum(t.numel() for t in tensors.values()),
              '模型与优化器全部为有限数': True, 'AdamW参数状态数': len(optimizer['state']),
              'AdamW更新步数': sorted(optimizer_steps), 'CPU随机状态完整': True,
              '最后验证步数': state['最后验证步数'],
              '已见训练索引数量': {k: len(set(v)) for k, v in state['已见原始索引'].items()},
              '纯训练小时': float(state['累计训练秒']) / 3600,
              '保存时间北京时间': dt.datetime.fromtimestamp(state['保存Unix时间'], ZONE).isoformat(timespec='seconds'),
              '模型张量形状': {k: list(v.shape) for k, v in tensors.items()}}
    del state, tensors, optimizer
    gc.collect()
    return result


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {'核查时间北京时间': dt.datetime.now(ZONE).isoformat(timespec='seconds'),
              '仅核查未启动训练或推理': True, '三组': {}, '问题': []}
    sampling_reference = None
    validation_reference = None
    config_reference = None
    shape_reference = None
    metric_fields = ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM']
    for letter, name, prompts in EXPERIMENTS:
        print(f'正在核验{letter}组：日志、40轮验证、最终及最佳断点', flush=True)
        try:
            directory = ROOT / '05_实验结果/记录' / name
            cfg_path = ROOT / '05_实验结果/配置' / (name + '.json')
            cfg = read_json(cfg_path)
            ensure(cfg['启用提示层'] == prompts and cfg['总训练步数'] == 20000, f'{name}: 提示设置或预算不符')
            config_base = {k: v for k, v in cfg.items() if k not in ('实验编号', '启用提示层')}
            if config_reference is None:
                config_reference = config_base
            ensure(config_base == config_reference, f'{name}: 除提示层外的训练条件不一致')
            manifest_path = ROOT / cfg['数据清单']
            manifest = read_json(manifest_path)
            expected_coverage = {k: len(v) for k, v in manifest['训练'].items()}
            identity = {'配置SHA256': sha(cfg_path), '数据清单SHA256': sha(manifest_path),
                        '训练脚本SHA256': sha(ROOT / '运行脚本/正式分段训练.py'),
                        '公共工具SHA256': sha(ROOT / '运行脚本/公共工具.py'),
                        '官方模型SHA256': sha(ROOT / '04_PromptIR实验/官方源码/net/model.py')}
            ensure(read_json(directory / '身份校验.json') == identity, f'{name}: 源码/配置/清单身份改变')
            status = read_json(directory / '运行状态.json')
            ensure(status['状态'] == '预算训练结束' and status['实际训练步数'] == 20000
                   and status['最后断点步数'] == 20000 and status['最后验证步数'] == 20000, f'{name}: 完成状态不一致')
            log = read_csv(directory / '训练日志.csv')
            ensure([int(r['步数']) for r in log] == list(range(1, 20001)), f'{name}: 日志缺步或重复')
            ensure(all(math.isfinite(float(r[k])) for r in log for k in ['L1损失', '学习率', '耗时秒']), f'{name}: 日志非有限值')
            sample_fields = ['步数', '任务', '训练索引', '噪声', '学习率']
            signatures = [tuple(r[k] for k in sample_fields) for r in log]
            if sampling_reference is None:
                sampling_reference = signatures
            ensure(signatures == sampling_reference, f'{name}: 采样或学习率与A不同')
            val_paths = sorted(directory.glob('独立验证_步数*'))
            ensure([p.name for p in val_paths] == [f'独立验证_步数{s:06d}' for s in range(500, 20001, 500)],
                   f'{name}: 40轮验证目录不全')
            validation_signatures, curve = [], []
            for path in val_paths:
                step = int(path.name.split('步数')[1])
                rows, groups = read_csv(path / '逐图指标.csv'), read_csv(path / '汇总指标.csv')
                ensure(len(rows) == 20 and all(int(r['步数']) == step for r in rows), f'{path}: 逐图数量或步数异常')
                ensure(Counter(r['任务'] for r in rows) == {'去噪': 12, '去雨': 4, '去雾': 4}, f'{path}: 任务计数异常')
                ensure(all(math.isfinite(float(r[k])) for r in rows for k in metric_fields), f'{path}: 非有限指标')
                ensure(len(groups) == 3, f'{path}: 汇总组数异常')
                for group in groups:
                    subset = [r for r in rows if r['任务'] == group['任务']]
                    ensure(len(subset) == int(group['样本数']), f'{path}: 汇总数量异常')
                    for field in metric_fields:
                        mean = sum(float(r[field]) for r in subset) / len(subset)
                        ensure(math.isclose(mean, float(group[field]), abs_tol=1e-9, rel_tol=1e-12), f'{path}: 汇总均值不符')
                for row in rows:
                    validation_signatures.append(tuple(row[k] for k in
                        ['步数', '任务', '清晰图', '噪声', '高度', '宽度', '输入PSNR', '输入SSIM']))
                score = sum(float(r['复原PSNR']) for r in groups) / 3
                note = read_json(path / '验证说明.json')
                ensure(math.isclose(score, note['按任务平均PSNR'], abs_tol=1e-9), f'{path}: 验证说明分数不符')
                curve.append({'步数': step, '按任务平均PSNR': score})
            if validation_reference is None:
                validation_reference = validation_signatures
            ensure(validation_signatures == validation_reference, f'{name}: 固定验证样本/输入指标与A不同')
            weights = RESOURCE / '模型权重/正式分段训练' / name
            latest = checkpoint(weights / '最新断点.pth', cfg, identity, 20000)
            best = checkpoint(weights / '最佳验证.pth', cfg, identity)
            ensure(latest['已见训练索引数量'] == expected_coverage, f'{name}: 数据覆盖不足')
            ensure(latest['最后验证步数'] == 20000, f'{name}: 最终验证未存入断点')
            best_curve = max(curve, key=lambda r: r['按任务平均PSNR'])
            ensure(best['步数'] == best_curve['步数'], f'{name}: 最佳权重不是验证选择结果')
            shapes = latest.pop('模型张量形状')
            best.pop('模型张量形状')
            if shape_reference is None:
                shape_reference = shapes
            ensure(shapes == shape_reference, f'{name}: 模型结构与A不同')
            report['三组'][letter] = {'状态': 'PASS', '实验编号': name, '提示层': prompts,
                '连续日志条数': len(log), '任务更新次数': dict(Counter(r['任务'] for r in log)),
                '独立验证轮数': len(curve), '每轮独立验证条目': 20,
                '训练采样与学习率和A一致': True, '固定验证与A一致': True,
                '身份校验': identity, '最新断点': latest, '最佳验证断点': best,
                '最佳验证': best_curve, '最终验证综合PSNR': curve[-1]['按任务平均PSNR'],
                '最终验证分任务': read_csv(directory / '独立验证_步数020000/汇总指标.csv'),
                '验证曲线': curve}
            print(f'{letter}组PASS：20000步、40轮验证、完整可加载断点', flush=True)
        except Exception as exc:
            report['三组'][letter] = {'状态': 'FAIL', '问题': str(exc)}
            report['问题'].append(f'{letter}: {exc}')
    a_dir = RESOURCE / '本机两万步模型测试/2026年10月12日_A组20000步_完整评价'
    try:
        complete, source = read_json(a_dir / '完成核验.json'), read_json(a_dir / '模型来源.json')
        rows = read_csv(a_dir / '逐图指标.csv')
        ensure(complete['状态'] == '完整评价已完成' and complete['样本数'] == complete['目标'] == 804, 'A完整评价未完成')
        ensure(source['权重']['SHA256'] == report['三组']['A']['最新断点']['SHA256'], 'A评价对应的模型不是当前最终断点')
        ensure(len(rows) == len({r['样本标识'] for r in rows}) == 804, 'A逐图测试缺失或重复')
        ensure(sorted(Counter(r['组别'] for r in rows).values()) == [68, 68, 68, 100, 500], 'A测试分组数量不符')
        counts = {filename: len(list((a_dir / '逐图结果').rglob(filename))) for filename in
                  ['完成记录.json', '退化输入.png', '清晰目标.png', '模型复原.png', '复原_float32.npy']}
        ensure(all(n == 804 for n in counts.values()), 'A测试输出数量不完整')
        report['A完整评价'] = {'状态': 'PASS', '数量': 804, '模型SHA匹配最终20000步': True, '文件计数': counts,
                              '范围': '核验指标表、文件数量与模型来源；未重新推理或逐一重算全部图像数组SHA'}
    except Exception as exc:
        report['A完整评价'] = {'状态': 'FAIL', '问题': str(exc)}
        report['问题'].append(f'A完整评价: {exc}')
    report['总体状态'] = 'PASS' if not report['问题'] else '存在问题'
    target = OUTPUT / 'ABC训练完成核验.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'总体状态': report['总体状态'], '问题': report['问题'], '报告': str(target)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
