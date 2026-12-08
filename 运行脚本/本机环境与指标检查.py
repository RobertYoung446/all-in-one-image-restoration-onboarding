"""核实本机环境、图像转换、指标和完整 PromptIR CPU 速度。"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import cv2
import skimage
from 公共工具 import ROOT, UPSTREAM, RESOURCES, read_rgb, tensor, array, metrics, make_model, load_weights, dump, git_head

torch.set_num_interop_threads(1)
results = []
for name in ['01_tensor.py', '02_autograd.py', '03_module.py', '04_train_loop.py', 'env_check.py']:
    r = subprocess.run([sys.executable, str(ROOT / '01_PyTorch基础' / name)], capture_output=True, text=True, encoding='utf-8', errors='replace', env={**__import__('os').environ, 'PYTHONIOENCODING': 'utf-8'})
    log = ROOT / '运行日志/本机基础检查' / (Path(name).stem + '.txt')
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(r.stdout + r.stderr, encoding='utf-8')
    results.append({'脚本': name, '返回码': r.returncode, '日志': str(log.relative_to(ROOT))})
    print('基础代码检查:', name, r.returncode, flush=True)
    if r.returncode:
        raise RuntimeError(r.stderr)

img = read_rgb(sorted((RESOURCES / '实验数据/去噪/测试/CBSD68').glob('*.png'))[0])
roundtrip = (array(tensor(img)) * 255).round().astype(np.uint8)
assert np.array_equal(img, roundtrip)
gt = img[:64, :64].astype(np.float32) / 255
same = metrics(gt, gt)
assert np.isinf(same['PSNR']) and abs(same['SSIM'] - 1) < 1e-6
rng = np.random.default_rng(42)
noise = rng.normal(size=gt.shape)
weak = metrics(np.clip(gt + noise * .02, 0, 1), gt)
strong = metrics(np.clip(gt + noise * .1, 0, 1), gt)
assert weak['PSNR'] > strong['PSNR'] and weak['SSIM'] > strong['SSIM']
print('图像读写与指标检查: PASS', flush=True)

model = make_model()
load_weights(model, RESOURCES / '模型权重/官方预训练.ckpt')
model.eval()
h, w = img.shape[:2]
h, w = h - h % 16, w - w % 16
x = tensor(img[:h, :w])
profiles = []
with torch.inference_mode():
    for threads in [1, 2, 4, 8]:
        torch.set_num_threads(threads)
        t = time.perf_counter()
        pred = model(x)
        seconds = time.perf_counter() - t
        assert pred.shape == x.shape and torch.isfinite(pred).all()
        profiles.append({'线程': threads, '图像尺寸': list(x.shape), '前向秒数': seconds})
        print('CPU 测速:', threads, round(seconds, 3), '秒', flush=True)
best = min(profiles, key=lambda r: r['前向秒数'])['线程']
dump(ROOT / '04_PromptIR实验/本机环境实测.json', {
    'Python': sys.version, '解释器': sys.executable, 'PyTorch': torch.__version__,
    'OpenCV': cv2.__version__, 'skimage': skimage.__version__, '系统': platform.platform(),
    'CUDA可用': torch.cuda.is_available(), '上游commit': git_head(UPSTREAM),
    '模型参数量': sum(p.numel() for p in model.parameters()), '基础检查': results,
    '指标检查': {'状态': 'PASS', '弱噪声': weak, '强噪声': strong},
    '图像张量往返': 'PASS', 'CPU测速': profiles, '后续推荐线程': best,
    '测速限制': '每个线程配置单次前向，仅用于本机排期；包含首次内核准备开销，非正式性能基准'})
print('本机检查完成，后续线程:', best, flush=True)
