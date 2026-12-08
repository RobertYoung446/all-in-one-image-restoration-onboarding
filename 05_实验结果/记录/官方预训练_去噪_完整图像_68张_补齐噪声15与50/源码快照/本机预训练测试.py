"""以官方完整 PromptIR 和预训练权重进行实际 CPU/GPU 评价。"""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from 公共工具 import (ROOT, RESOURCES, DATA, UPSTREAM, setup, make_model,
                     load_weights, read_rgb, tensor, array, metrics, dump,
                     write_csv, save_comparison, sha256, git_head)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--任务', choices=['去噪', '去雨', '去雾'], default='去噪')
    p.add_argument('--数量', type=int, default=3, help='0 表示全部样本')
    p.add_argument('--裁剪', type=int, default=128, help='0 表示完整图像，仅按官方规则裁成16倍数')
    p.add_argument('--噪声', type=int, nargs='+', default=[15, 25, 50])
    p.add_argument('--线程', type=int, default=4)
    p.add_argument('--实验后缀', default='', help='额外实验名称，保留已有结果')
    p.add_argument('--断点继续', action='store_true', help='同配置继续未完成的逐图评价')
    args = p.parse_args()
    if args.裁剪 and (args.裁剪 < 16 or args.裁剪 % 16):
        p.error('裁剪尺寸必须为不小于16的16倍数')
    device = setup(args.线程)
    weight = RESOURCES / '模型权重' / '官方预训练.ckpt'
    model = make_model().to(device)
    load_weights(model, weight)
    model.eval()
    if args.任务 == '去噪':
        files = sorted((DATA / '去噪/测试/CBSD68').glob('*.png'))
    else:
        files = sorted(p for p in (DATA / args.任务 / '测试/退化图').glob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'})
    if args.数量:
        files = files[:args.数量]
    if not files:
        raise RuntimeError(f'{args.任务}测试数据尚未准备')
    scope = '完整图像' if args.裁剪 == 0 else f'中心裁剪{args.裁剪}'
    exp = f'官方预训练_{args.任务}_{scope}_{len(files)}张'
    if args.实验后缀:
        if any(c in args.实验后缀 for c in '/\\:'):
            p.error('实验后缀不能包含路径字符')
        exp += '_' + args.实验后缀
    out = ROOT / '05_实验结果/记录' / exp
    figs = ROOT / '05_实验结果/图片' / exp
    rows = []
    started = time.perf_counter()
    signature = {'任务': args.任务, '裁剪': args.裁剪, '噪声': args.噪声,
                 '文件': [str(f) for f in files], '权重SHA256': sha256(weight),
                 '脚本SHA256': sha256(Path(__file__)),
                 '公共工具SHA256': sha256(ROOT / '运行脚本/公共工具.py')}
    signature_path = out / '断点配置.json'
    if args.断点继续 and (out / '逐图指标.csv').exists():
        if not signature_path.exists() or json.loads(signature_path.read_text(encoding='utf-8')) != signature:
            raise RuntimeError('断点配置、代码或权重不一致，拒绝混合结果')
        with (out / '逐图指标.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            for key in ['噪声强度', '高度', '宽度']:
                row[key] = int(row[key])
            for key in ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM', '推理秒数']:
                row[key] = float(row[key])
    elif (out / '逐图指标.csv').exists() and args.实验后缀:
        raise RuntimeError('同名实验已经存在，请用断点继续或选择新名称')
    dump(signature_path, signature)
    snapshots = out / '源码快照'
    snapshots.mkdir(parents=True, exist_ok=True)
    for name in ['本机预训练测试.py', '公共工具.py']:
        (snapshots / name).write_bytes((ROOT / '运行脚本' / name).read_bytes())
    done = {(r['图像'], r['噪声强度']) for r in rows}
    dump(out / '运行状态.json', {'状态': '运行中', '实验': exp, '参数': vars(args)})
    for sigma in args.噪声 if args.任务 == '去噪' else [0]:
        rng = np.random.RandomState(0)
        for i, path in enumerate(files):
            if args.任务 == '去噪':
                gt = read_rgb(path)
                inp = None
            else:
                gtpath = DATA / args.任务 / '测试/清晰图' / path.name
                if args.任务 == '去雨' and not gtpath.exists():
                    gtpath = gtpath.with_name(path.name.replace('rain-', 'norain-'))
                if args.任务 == '去雾' and not gtpath.exists():
                    gtpath = gtpath.with_name(path.name.split('_')[0] + '.png')
                gt, inp = read_rgb(gtpath), read_rgb(path)
                if gt.shape != inp.shape:
                    raise ValueError(f'配对尺寸不一致: {path}')
            h, w = gt.shape[:2]
            ch, cw = h - h % 16, w - w % 16
            if args.裁剪:
                ch, cw = min(ch, args.裁剪), min(cw, args.裁剪)
            y, x = (h - ch) // 2, (w - cw) // 2
            gt = gt[y:y+ch, x:x+cw]
            if inp is None:
                inp = np.clip(gt + rng.randn(*gt.shape) * sigma, 0, 255).astype(np.uint8)
            else:
                inp = inp[y:y+ch, x:x+cw]
            # 仍生成已完成样本的噪声，保证后续 RandomState 顺序与首次一致。
            if (path.name, sigma) in done:
                continue
            begin = time.perf_counter()
            with torch.inference_mode():
                pred = array(model(tensor(inp).to(device)))
            elapsed = time.perf_counter() - begin
            truth = gt.astype(np.float32) / 255
            degraded = inp.astype(np.float32) / 255
            before, after = metrics(degraded, truth), metrics(pred, truth)
            row = {'任务': args.任务, '图像': path.name, '噪声强度': sigma,
                   '高度': ch, '宽度': cw, '输入PSNR': before['PSNR'], '复原PSNR': after['PSNR'],
                   '输入SSIM': before['SSIM'], '复原SSIM': after['SSIM'], '推理秒数': elapsed}
            rows.append(row)
            temporary = out / '逐图指标.临时.csv'
            write_csv(temporary, rows)
            temporary.replace(out / '逐图指标.csv')
            dump(out / '运行状态.json', {'状态': '运行中', '实验': exp,
                 '已完成评价次数': len(rows), '计划评价次数': len(files) * (len(args.噪声) if args.任务 == '去噪' else 1)})
            print(f'{exp} {i+1}/{len(files)} sigma={sigma} PSNR={after["PSNR"]:.3f} SSIM={after["SSIM"]:.4f} {elapsed:.2f}秒', flush=True)
            if i < 3:
                tag = f'{path.stem}_噪声{sigma}'
                save_comparison(figs / f'{tag}_对比.png', degraded, pred, truth, f'PSNR {after["PSNR"]:.2f} / SSIM {after["SSIM"]:.4f}')
                Image.fromarray((pred * 255).round().astype(np.uint8)).save(figs / f'{tag}_复原.png')
    summary = []
    for sigma in sorted(set(r['噪声强度'] for r in rows)):
        group = [r for r in rows if r['噪声强度'] == sigma]
        summary.append({'任务': args.任务, '噪声强度': sigma, '样本数': len(group),
                        **{k: float(np.mean([r[k] for r in group])) for k in ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM', '推理秒数']}})
    write_csv(out / '汇总指标.csv', summary)
    dump(out / '运行元数据.json', {'实验': exp, '范围': scope, '状态': '已完成',
         '参数': vars(args), '设备': str(device), 'PyTorch': torch.__version__,
         '上游commit': git_head(UPSTREAM), '本项目HEAD': git_head(ROOT),
         '本项目代码快照说明': '当前工作区有未提交变更；源码另存快照并记录哈希',
         '脚本SHA256': sha256(Path(__file__)), '权重': str(weight), '权重SHA256': sha256(weight),
         '模型参数量': sum(v.numel() for v in model.parameters()),
         '指标协议': 'RGB float32, data_range=1, skimage SSIM channel_axis=-1; 输出clamp[0,1]后计算，保存PNG前计算',
         '噪声协议': '每个sigma重置NumPy RandomState(0)，噪声加到uint8图，clip到[0,255]后转uint8',
         '总秒数': time.perf_counter()-started,
         '限制': '中心裁剪或样本子集不能作为论文完整基准复现；本适配脚本测试顺序和版本需与论文协议另核对'})
    dump(out / '运行状态.json', {'状态': '已完成', '实验': exp, '评价次数': len(rows)})


if __name__ == '__main__':
    main()
