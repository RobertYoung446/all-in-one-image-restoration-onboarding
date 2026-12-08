"""执行官方 scikit-image v0.19.3 SSIM 核心及原版兼容装饰器，核对现代接口。

旧版源码及 BSD 许可证完整保留在同目录的“指标来源”。本脚本不安装旧包，
不改动图像、不运行神经网络，仅在当前 NumPy/SciPy 上比较两个 SSIM 实现。
"""
from pathlib import Path
import ast
import csv
import functools
import hashlib
import inspect
import json
import sys
import types
import warnings
from collections.abc import Iterable

import numpy as np
import scipy
from scipy.ndimage import uniform_filter
import skimage
from skimage.filters import gaussian
from skimage.metrics import structural_similarity as modern_ssim
from skimage.util.arraycrop import crop
from skimage.util.dtype import dtype_range
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = Path('E:/图像复原实验资源/实验数据')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_old_ssim():
    source_dir = OUT / '指标来源'
    utility_source = source_dir / 'scikit-image_v0.19.3_shared_utils.py'
    names = {
        '_get_stack_rank', '_is_wrapped', '_get_stack_length',
        '_DecoratorBaseClass', 'docstring_add_deprecated', 'deprecate_kwarg',
        'deprecate_multichannel_kwarg', 'check_shape_equality', 'slice_at_axis',
        '_supported_float_type',
    }
    parsed = ast.parse(utility_source.read_text(encoding='utf8'))
    selected = []
    for node in parsed.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'new_float_type'
            for target in node.targets
        ):
            selected.append(node)
    env = dict(np=np, scipy=scipy, inspect=inspect, functools=functools,
               sys=sys, warnings=warnings, Iterable=Iterable)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(utility_source), 'exec'), env)
    old_source = source_dir / 'scikit-image_v0.19.3_structural_similarity.py'
    parsed = ast.parse(old_source.read_text(encoding='utf8'))
    node = next(n for n in parsed.body
                if isinstance(n, ast.FunctionDef) and n.name == 'structural_similarity')
    env.update(utils=types.SimpleNamespace(**env), uniform_filter=uniform_filter,
               gaussian=gaussian, crop=crop, dtype_range=dtype_range, warn=warnings.warn)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(old_source), 'exec'), env)
    return env['structural_similarity']


def read(path):
    with Image.open(path) as im:
        value = np.asarray(im.convert('RGB'), dtype=np.uint8)
    h, w = value.shape[:2]
    dh, dw = h % 16, w % 16
    return value[dh//2:h-dh+dh//2, dw//2:w-dw+dw//2].copy()


def rows_of_pairs():
    images = ROOT / '05_实验结果/图片'
    for task, group in [
        ('去雨', '官方预训练_去雨_完整图像_100张_全集补齐'),
        ('去雾', '官方预训练_去雾_完整图像_500张_全集补齐'),
    ]:
        for path in sorted((DATA / task / '测试/退化图').iterdir())[:3]:
            target_name = path.name.replace('rain-', 'norain-') if task == '去雨' else path.name.split('_')[0]+'.png'
            gt = DATA / task / '测试/清晰图' / target_name
            restored = images / group / (path.stem+'_噪声0_复原.png')
            yield task, '退化输入', path, gt, read(path), read(gt)
            yield task, '既有复原PNG', restored, gt, read(restored), read(gt)
    for sigma in [15, 25, 50]:
        group = '官方预训练_去噪_完整图像_68张' if sigma == 25 else '官方预训练_去噪_完整图像_68张_补齐噪声15与50'
        rng = np.random.RandomState(0)
        for gt in sorted((DATA / '去噪/测试/CBSD68').glob('*.png'))[:3]:
            truth = read(gt)
            inp = np.clip(truth + rng.randn(*truth.shape)*sigma, 0, 255).astype(np.uint8)
            restored = images / group / (gt.stem+f'_噪声{sigma}_复原.png')
            yield f'去噪σ{sigma}', '固定合成噪声输入', gt, gt, inp, truth
            yield f'去噪σ{sigma}', '既有复原PNG', restored, gt, read(restored), truth


def main():
    old_ssim = load_old_ssim()
    rows = []
    for task, kind, source, target, inp, gt in rows_of_pairs():
        inp, gt = inp.astype(np.float32)/255, gt.astype(np.float32)/255
        assert inp.shape == gt.shape
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            old = float(old_ssim(gt, inp, data_range=1, multichannel=True))
        modern = float(modern_ssim(gt, inp, data_range=1, channel_axis=-1))
        explicit = float(modern_ssim(gt, inp, data_range=1, channel_axis=-1,
                                    win_size=7, gaussian_weights=False,
                                    use_sample_covariance=True, K1=.01, K2=.03))
        rows.append({'任务':task, '输入类型':kind, '输入来源':str(source), 'GT':str(target),
                     '输入文件SHA256':sha(source), 'GT文件SHA256':sha(target),
                     '参与计算输入float32SHA256':hashlib.sha256(inp.tobytes()).hexdigest(),
                     '高度':inp.shape[0], '宽度':inp.shape[1],
                     '旧版0.19.3SSIM':old, '现代默认SSIM':modern,
                     '现代显式参数SSIM':explicit, '旧现代绝对差':abs(old-modern),
                     '现代默认显式绝对差':abs(modern-explicit),
                     '旧版兼容警告数':len(captured)})
    largest = max(r['旧现代绝对差'] for r in rows)
    result = {'结论':'PASS' if largest < 1e-12 else '存在差异', '比较次数':len(rows),
              '旧现代最大绝对差':largest,
              '说明':'执行官方v0.19.3原始函数AST及原始deprecate_multichannel_kwarg装饰器；真实输入和既有量化复原图均参与；不加载或运行PromptIR。',
              '限制':'旧源码和现代函数均运行于当前NumPy/SciPy，验证SSIM源码与接口等价，不宣称重建全部旧二进制环境；既有PNG量化数值不等同原float32论文分数。',
              '环境':{'Python':sys.version, 'NumPy':np.__version__, 'SciPy':scipy.__version__, 'scikit-image':skimage.__version__},
              '核心函数SHA256':sha(OUT/'指标来源/scikit-image_v0.19.3_structural_similarity.py'),
              '旧工具函数SHA256':sha(OUT/'指标来源/scikit-image_v0.19.3_shared_utils.py'),
              '核查脚本SHA256':sha(__file__), '逐项':rows}
    (OUT/'旧版现代SSIM等价自检.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (OUT/'旧版现代SSIM等价自检.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k!='逐项'},ensure_ascii=False,indent=2))
    if result['结论']!='PASS':
        raise SystemExit(1)


if __name__=='__main__':
    main()
