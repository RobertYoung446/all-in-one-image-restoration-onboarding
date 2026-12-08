"""PromptIR CPU/GPU 共用工具。保留官方模型与参数命名。"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import time
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / '04_PromptIR实验' / '官方源码'
RESOURCES = Path(os.environ.get('IR_RESOURCE_ROOT', 'E:/图像复原实验资源'))
DATA = RESOURCES / '实验数据'


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha256(path):
    h = hashlib.sha256()
    with open(resolve_data(path), 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git_head(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def make_model(prompts=(1, 2, 3), seed=42):
    torch.manual_seed(seed)
    spec = importlib.util.spec_from_file_location('promptir_official_model', UPSTREAM / 'net' / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.PromptIR(decoder=True)
    for level in (1, 2, 3):
        if level not in prompts:
            # 禁用提示信息；保留交互和降维层，以保持官方通道尺寸与参数结构。
            getattr(model, f'prompt{level}').register_forward_hook(lambda m, ins, out: torch.zeros_like(out))
    return model


def load_weights(model, path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('state_dict', checkpoint)
    state = {k.removeprefix('net.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return checkpoint


def resolve_data(path):
    value = str(path).replace('\\', '/')
    original = 'E:/图像复原实验资源/'
    if value.startswith(original):
        return RESOURCES / value[len(original):]
    return Path(path)


def read_rgb(path):
    with Image.open(resolve_data(path)) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8).copy()


def tensor(arr):
    return torch.from_numpy(arr.astype(np.float32).transpose(2, 0, 1) / 255).unsqueeze(0)


def array(x):
    return x.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()


def metrics(pred, gt):
    return {'PSNR': float(peak_signal_noise_ratio(gt, pred, data_range=1)),
            'SSIM': float(structural_similarity(gt, pred, data_range=1, channel_axis=-1))}


def save_comparison(path, inp, restored, gt, label):
    imgs = [Image.fromarray(np.clip(a * 255, 0, 255).round().astype(np.uint8)) for a in [inp, restored, gt]]
    w, h = imgs[0].size
    canvas = Image.new('RGB', (w * 3, h + 56), 'white')
    candidates = ['C:/Windows/Fonts/msyh.ttc', '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                  '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
    found = next((f for f in candidates if Path(f).exists()), None)
    font = ImageFont.truetype(found, 15) if found else ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for i, (im, title) in enumerate(zip(imgs, ['退化输入', '模型复原', '清晰目标'])):
        canvas.paste(im, (i * w, 56))
        draw.text((i * w + 4, 5), title, fill='black', font=font)
    draw.text((4, 29), label, fill='black', font=font)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('没有实际指标，不生成空结果表')
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(threads=4):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
