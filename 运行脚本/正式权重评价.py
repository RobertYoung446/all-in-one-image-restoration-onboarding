"""用正式自训练 PromptIR 权重评价；独立于训练和验证，不自动启动全集。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from PIL import Image

from 公共工具 import (ROOT, RESOURCES, DATA, UPSTREAM, setup, make_model,
                     read_rgb, tensor, array, metrics, save_comparison, resolve_data)
from 正式分段训练 import ExperimentLock, atomic_json, digest


FIELDS = ['任务', '样本键', '图像', '清晰图', '退化图', '噪声强度', '高度', '宽度',
          '输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM', '推理秒数']


def frozen_weight(path):
    """同一文件句柄先校验再加载，避免训练替换 latest 时出现哈希与参数不对应。"""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
        f.seek(0)
        state = torch.load(f, map_location='cpu', weights_only=True)
    return state, h.hexdigest()


def fallback_rows(task):
    if task == '去噪':
        return [{'任务': task, '清晰图': str(p), '退化图': None, '噪声': sigma}
                for sigma in [15, 25, 50] for p in sorted((DATA / '去噪/测试/CBSD68').glob('*.png'))]
    result = []
    for p in sorted((DATA / task / '测试/退化图').glob('*')):
        if p.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp'}:
            continue
        gt = DATA / task / '测试/清晰图' / p.name
        if task == '去雨' and not gt.exists():
            gt = gt.with_name(p.name.replace('rain-', 'norain-'))
        if task == '去雾' and not gt.exists():
            gt = gt.with_name(p.name.split('_')[0]+'.png')
        result.append({'任务': task, '清晰图': str(gt), '退化图': str(p), '噪声': 0})
    return result


def test_plan(manifest, task, count):
    test = manifest.get('测试')
    if isinstance(test, dict):
        raw = test.get(task, [])
    elif isinstance(test, list):
        raw = [r for r in test if r['任务'] == task]
    elif test is None:
        raw = fallback_rows(task)
    else:
        raise ValueError('测试清单结构应为扁平列表或按任务字典')
    pairs = {}
    for row in raw:
        sigmas = [int(row['噪声'])] if task == '去噪' and '噪声' in row else ([15, 25, 50] if task == '去噪' else [0])
        gt = str(resolve_data(row['清晰图']).resolve())
        inp = str(resolve_data(row['退化图']).resolve()) if row.get('退化图') else None
        if task != '去噪' and inp is None:
            raise ValueError(f'{task} 测试缺少退化图：{row}')
        for sigma in sigmas:
            key = (sigma, gt, inp)
            pairs[key] = {'任务': task, '清晰图': gt, '退化图': inp, '噪声': sigma}
    if not pairs:
        raise RuntimeError(f'{task} 测试数据为空')
    groups = {}
    for sigma, gt, inp in sorted(pairs, key=lambda k: (k[0], k[1], k[2] or '')):
        groups.setdefault(sigma, []).append(pairs[(sigma, gt, inp)])
    total_available = {str(s): len(group) for s, group in groups.items()}
    selected = []
    for sigma, group in groups.items():
        selected.extend(group[:count] if count else group)
    for row in selected:
        for name in ['清晰图', '退化图']:
            if row.get(name) and not Path(row[name]).is_file():
                raise FileNotFoundError(row[name])
        signature = json.dumps(row, ensure_ascii=False, sort_keys=True).encode('utf-8')
        row['样本键'] = hashlib.sha256(signature).hexdigest()
    return selected, total_available, test is not None


def crop_pair(row, crop, rng):
    gt = read_rgb(row['清晰图'])
    inp = read_rgb(row['退化图']) if row.get('退化图') else None
    if inp is not None and gt.shape != inp.shape:
        raise ValueError(f'配对尺寸不一致：{row}')
    h, w = gt.shape[:2]
    ch, cw = h-h % 16, w-w % 16
    if crop:
        ch, cw = min(ch, crop), min(cw, crop)
    if min(ch, cw) < 16:
        raise ValueError('测试图像小于 16 像素')
    y, x = (h-ch)//2, (w-cw)//2
    gt = gt[y:y+ch, x:x+cw]
    if row['任务'] == '去噪':
        # 与既有预训练评价完全相同：每级噪声重置 RandomState(0)，先clip再uint8。
        inp = np.clip(gt+rng.randn(*gt.shape)*row['噪声'], 0, 255).astype(np.uint8)
    else:
        inp = inp[y:y+ch, x:x+cw]
    return inp, gt


def load_rows(path, plan):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise RuntimeError('已有指标表结构不一致')
        rows = list(reader)
    valid = {r['样本键'] for r in plan}
    seen = set()
    for row in rows:
        if row['样本键'] not in valid or row['样本键'] in seen:
            raise RuntimeError('已有结果存在重复或不在计划中的样本')
        seen.add(row['样本键'])
        for key in ['噪声强度', '高度', '宽度']:
            row[key] = int(row[key])
        for key in ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM', '推理秒数']:
            row[key] = float(row[key])
    return rows


def evaluate(model, cfg, manifest, task, args, weight, weight_hash, step, identity, device):
    plan, available, from_manifest = test_plan(manifest, task, args.数量)
    unique_images = len({(r['清晰图'], r['退化图']) for r in plan})
    scope = '完整图像' if not args.裁剪 else f'中心裁剪{args.裁剪}'
    exp = f'自训练_{cfg["实验编号"]}_{task}_{scope}_{unique_images}张_步数{step:06d}_{args.实验后缀}'
    out = ROOT / '05_实验结果/记录' / exp
    figs = ROOT / '05_实验结果/图片' / exp
    out.mkdir(parents=True, exist_ok=True)
    signature = {**identity, '任务': task, '裁剪': args.裁剪, '数量参数': args.数量,
                 '线程': args.线程, '权重SHA256': weight_hash, '权重训练步数': step,
                 '启用提示层': cfg['启用提示层'], '实际测试计划': plan,
                 '测试清单来源': '正式manifest测试字段' if from_manifest else '已下载基准目录',
                 '测试清单每级总数量': available}
    with ExperimentLock(out / '独占评价锁.json'):
        signature_path = out / '断点配置.json'
        csv_path = out / '逐图指标.csv'
        if signature_path.exists():
            previous = json.loads(signature_path.read_text(encoding='utf-8'))
            if previous != signature:
                raise RuntimeError('权重、全局步数、数据清单、评价计划或源码已改变，拒绝混合结果')
            if not args.断点继续:
                raise RuntimeError('同名评价存在，请选择新实验后缀或加 --断点继续')
        elif csv_path.exists():
            raise RuntimeError('已有指标缺少身份配置，拒绝覆盖')
        rows = load_rows(csv_path, plan)
        atomic_json(signature_path, signature)
        snapshots = out / '源码快照'
        snapshots.mkdir(exist_ok=True)
        for name in ['正式权重评价.py', '正式分段训练.py', '公共工具.py']:
            source = ROOT / '运行脚本' / name
            target = snapshots / name
            if target.exists() and digest(target) != digest(source):
                raise RuntimeError('已有源码快照不同，拒绝覆盖')
            target.write_bytes(source.read_bytes())
        done = {r['样本键'] for r in rows}
        started = time.perf_counter()
        if not csv_path.exists():
            with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
        def status(value, error=None):
            obj = {'状态': value, '实验': exp, '权重训练步数': step, '权重SHA256': weight_hash,
                   '已完成评价次数': len(rows), '计划评价次数': len(plan),
                   '本次耗时秒': time.perf_counter()-started, '更新Unix时间': time.time()}
            if error:
                obj['错误'] = error
            atomic_json(out / '运行状态.json', obj)
        status('运行中')
        current_sigma, rng = None, None
        try:
            with csv_path.open('a', encoding='utf-8', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                for index, row in enumerate(plan):
                    if current_sigma != row['噪声']:
                        current_sigma, rng = row['噪声'], np.random.RandomState(0)
                    inp, gt = crop_pair(row, args.裁剪, rng)
                    # 已完成图片仍读取并生成噪声，保证恢复后下一张输入与首跑完全一致。
                    if row['样本键'] in done:
                        continue
                    begin = time.perf_counter()
                    with torch.inference_mode():
                        pred = array(model(tensor(inp).to(device)))
                    elapsed = time.perf_counter()-begin
                    truth, degraded = gt.astype(np.float32)/255, inp.astype(np.float32)/255
                    before, after = metrics(degraded, truth), metrics(pred, truth)
                    measured = {'任务': task, '样本键': row['样本键'], '图像': Path(row['清晰图']).name,
                                '清晰图': row['清晰图'], '退化图': row['退化图'] or '',
                                '噪声强度': row['噪声'], '高度': gt.shape[0], '宽度': gt.shape[1],
                                '输入PSNR': before['PSNR'], '复原PSNR': after['PSNR'],
                                '输入SSIM': before['SSIM'], '复原SSIM': after['SSIM'], '推理秒数': elapsed}
                    writer.writerow(measured)
                    f.flush()
                    # 逐图持久化；此处测试最多数百张，主动同步方便恢复。
                    os.fsync(f.fileno())
                    rows.append(measured)
                    done.add(row['样本键'])
                    status('运行中')
                    print(f'{exp} {len(rows)}/{len(plan)} sigma={row["噪声"]} PSNR={after["PSNR"]:.3f} SSIM={after["SSIM"]:.4f} {elapsed:.2f}秒', flush=True)
                    if index < 3:
                        tag = f'{index+1:02d}_{Path(row["清晰图"]).stem}_噪声{row["噪声"]}'
                        save_comparison(figs / f'{tag}_对比.png', degraded, pred, truth,
                                        f'自训练 步数 {step} PSNR {after["PSNR"]:.2f} SSIM {after["SSIM"]:.4f}')
                        Image.fromarray((pred*255).round().astype(np.uint8)).save(figs / f'{tag}_复原.png')
        except BaseException as exc:
            (out / '异常记录.txt').write_text(traceback.format_exc(), encoding='utf-8')
            status('评价中断，可断点继续', f'{type(exc).__name__}: {exc}')
            raise
        summary = []
        for sigma in sorted({r['噪声强度'] for r in rows}):
            group = [r for r in rows if r['噪声强度'] == sigma]
            summary.append({'任务': task, '噪声强度': sigma, '样本数': len(group),
                            **{k: float(np.mean([r[k] for r in group])) for k in
                               ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM', '推理秒数']}})
        with (out / '汇总指标.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        atomic_json(out / '运行元数据.json', {
            '状态': '已完成', '实验': exp, '配置实验编号': cfg['实验编号'], '配置': cfg,
            '启用提示层': cfg['启用提示层'], '范围': scope, '权重': str(weight),
            '权重SHA256': weight_hash, '权重实际训练步数': step, '身份校验': signature,
            '参数': vars(args), '设备': str(device), 'PyTorch': str(torch.__version__),
            '模型参数量': sum(p.numel() for p in model.parameters()),
            '实际图像数量': unique_images, '实际评价次数': len(rows), '测试每级总数量': available,
            '是否测试清单全集': all(sum(r['噪声强度'] == int(s) for r in rows) == n for s, n in available.items()),
            '是否完整图像': args.裁剪 == 0,
            '指标协议': '与本机预训练评价一致：RGB float32/data_range=1，skimage SSIM channel_axis=-1；输出clamp[0,1]后且保存PNG前计算',
            '噪声协议': '每个sigma重置NumPy RandomState(0)，固定GT路径排序，clip[0,255]后转uint8；恢复仍推进已完成样本的噪声序列',
            '总秒数': time.perf_counter()-started,
            '限制': '自训练checkpoint按实际global_step记录；裁剪/子集不能称完整基准，完整评价仍不自动证明论文训练协议复现'})
        status('已完成')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--配置', required=True)
    p.add_argument('--权重', default=None)
    p.add_argument('--任务', choices=['去噪', '去雨', '去雾', '全部'], default='全部')
    p.add_argument('--数量', type=int, default=0, help='每级噪声/每个任务选择前N张，0为测试清单全集')
    p.add_argument('--裁剪', type=int, default=0, help='0为完整图像，仅按既有规则中心裁为16倍数')
    p.add_argument('--线程', type=int, default=8)
    p.add_argument('--实验后缀', default='自训练评价')
    p.add_argument('--断点继续', action='store_true')
    args = p.parse_args()
    if args.数量 < 0 or args.线程 < 1:
        p.error('数量不能为负，线程必须为正')
    if args.裁剪 and (args.裁剪 < 16 or args.裁剪 % 16):
        p.error('裁剪尺寸必须为不小于16的16倍数')
    if not args.实验后缀 or any(c in args.实验后缀 for c in '/\\:'):
        p.error('实验后缀不能为空或含路径字符')
    cfg_path = Path(args.配置).resolve()
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    manifest_path = Path(cfg['数据清单'])
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    weight = Path(args.权重).resolve() if args.权重 else RESOURCES / '模型权重/正式分段训练' / cfg['实验编号'] / '最新断点.pth'
    checkpoint, weight_hash = frozen_weight(weight)
    expected = checkpoint.get('身份校验', {}).get('配置SHA256')
    if expected != digest(cfg_path):
        raise RuntimeError('checkpoint配置SHA与提供配置不一致，拒绝使用不同提示层或实验权重')
    if checkpoint.get('身份校验', {}).get('数据清单SHA256') != digest(manifest_path):
        raise RuntimeError('checkpoint数据清单SHA与配置当前指向清单不一致')
    if checkpoint.get('身份校验', {}).get('官方模型SHA256') != digest(UPSTREAM / 'net/model.py'):
        raise RuntimeError('当前官方模型源码与训练checkpoint记录不同')
    if checkpoint.get('身份校验', {}).get('公共工具SHA256') != digest(ROOT / '运行脚本/公共工具.py'):
        raise RuntimeError('当前提示层适配和公共工具与训练checkpoint记录不同')
    step = int(checkpoint['global_step'])
    device = setup(args.线程)
    model = make_model(tuple(cfg['启用提示层']), int(cfg['随机种子'])).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    model.eval()
    identity = {'配置SHA256': digest(cfg_path), '数据清单SHA256': digest(manifest_path),
                '评价脚本SHA256': digest(__file__), '公共工具SHA256': digest(ROOT / '运行脚本/公共工具.py'),
                '正式训练工具SHA256': digest(ROOT / '运行脚本/正式分段训练.py'),
                '官方模型SHA256': digest(UPSTREAM / 'net/model.py')}
    for task in ['去噪', '去雨', '去雾'] if args.任务 == '全部' else [args.任务]:
        evaluate(model, cfg, manifest, task, args, weight, weight_hash, step, identity, device)


if __name__ == '__main__':
    main()
