"""在 CPU 上执行发布权重的官方测试协议，逐图保存可追溯的汇报数据。

不修改官方源码、训练配置或旧结果。支持图像边界暂停与身份校验后续跑。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Anaconda 的本地扩展需要此目录；只影响本进程。
_dll_handles = []
_bin = Path(sys.prefix) / 'Library' / 'bin'
if _bin.exists():
    os.environ['PATH'] = str(_bin) + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        _dll_handles.append(os.add_dll_directory(str(_bin)))

import argparse
import ast
import csv
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import platform
import shutil
import subprocess
import threading
import time
import traceback
from types import MethodType

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / '04_PromptIR实验' / '官方源码'
RESOURCE = Path(os.environ.get('IR_RESOURCE_ROOT', 'E:/图像复原实验资源'))
DATA = RESOURCE / '实验数据'
WEIGHT = RESOURCE / '模型权重' / '官方预训练.ckpt'
DEFAULT_OUTPUT = RESOURCE / '论文指标复现' / '2026年10月12日_官方协议完整评价'
PAPER = {
    '去噪_σ15': (33.98, 0.933), '去噪_σ25': (31.31, 0.888),
    '去噪_σ50': (28.06, 0.799), '去雨_Rain100L': (36.37, 0.972),
    '去雾_SOTS户外': (30.58, 0.974),
}
PROTOCOL = {
    '版本': 1, '设备': 'CPU', '模型': '官方完整 PromptIR(decoder=True)，严格载入发布权重',
    '批量': 1, '顺序': '冻结本机 os.listdir 顺序，σ15→σ25→σ50→Rain100L→SOTS户外',
    '随机数': 'np.random.seed(0) 仅一次；续跑仍生成已完成样本的噪声以重放全局随机流',
    '裁剪': '直接执行官方 crop_img(base=16)，居中裁为16的倍数，不缩放、不分块',
    '噪声': '直接执行官方 DenoiseTestDataset：float64 randn，clip[0,255] 后 uint8',
    '张量': '等价 torchvision ToTensor：uint8 HWC→CHW contiguous float32 /255',
    '指标': '直接执行官方 compute_psnr_ssim；旧 multichannel=True 兼容为 channel_axis=-1；data_range=1；均匀7窗默认样本协方差',
    '输出': '指标采用 clamp 后 float32；NPY 保存 HWC float32；PNG 按官方 clip(x*255).astype(uint8) 截断',
    '路径适配': '官方 Dataset __getitem__ 原样执行，仅用中文实际路径及冻结输入/GT 映射替代目录拼接；Rain100L rain-xxx 对应 norain-xxx',
    '局限': '发布权重、公开数据和可见测试代码的复现；论文数字不作为调参目标；CPU 与论文 GPU、历史依赖及发布时文件顺序可能不同',
}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest_json(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    with temp.open('wb') as f:
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_json(path, obj):
    atomic_bytes(path, json.dumps(obj, ensure_ascii=False, indent=2,
                                 allow_nan=False).encode('utf-8'))


def atomic_csv(path, rows):
    if not rows:
        return
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode('utf-8-sig'))


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %z')


def process_alive(pid):
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        kernel.GetExitCodeProcess.restype = ctypes.c_bool
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            # 拒绝访问也不能假设进程已结束。
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ToTensorEquivalent:
    def __call__(self, image):
        arr = np.asarray(image)
        if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError('只接受 uint8 RGB 图像')
        return torch.from_numpy(arr.transpose(2, 0, 1).copy()).contiguous().to(torch.float32).div(255)


def old_ssim_compat(a, b, **kwargs):
    multi = kwargs.pop('multichannel', False)
    if multi:
        kwargs['channel_axis'] = -1
    return structural_similarity(a, b, **kwargs)


def extract_official():
    namespace = {'np': np, 'torch': torch, 'os': os, 'Image': Image,
                 'Dataset': torch.utils.data.Dataset, 'ToTensor': ToTensorEquivalent,
                 'peak_signal_noise_ratio': peak_signal_noise_ratio,
                 'structural_similarity': old_ssim_compat}
    selected = [
        (OFFICIAL / 'utils/image_utils.py', {'crop_img'}),
        (OFFICIAL / 'utils/dataset_utils.py', {'DenoiseTestDataset', 'DerainDehazeDataset'}),
        (OFFICIAL / 'utils/val_utils.py', {'compute_psnr_ssim'}),
    ]
    for path, names in selected:
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        if {node.name for node in nodes} != names:
            raise RuntimeError(f'官方源码缺少指定函数：{path}')
        module = ast.Module(body=nodes, type_ignores=[])
        exec(compile(module, str(path), 'exec'), namespace)
    return namespace


def enumerate_manifest():
    noise_dir = DATA / '去噪/测试/CBSD68'
    rain_dir = DATA / '去雨/测试/退化图'
    haze_dir = DATA / '去雾/测试/退化图'
    # 与官方 os.listdir 一致，不排序；任何额外文件均拒绝悄悄过滤。
    orders = {key: os.listdir(path) for key, path in
              [('去噪', noise_dir), ('去雨', rain_dir), ('去雾', haze_dir)]}
    expected = {'去噪': 68, '去雨': 100, '去雾': 500}
    for key, names in orders.items():
        if len(names) != expected[key] or any(Path(n).suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp'} for n in names):
            raise RuntimeError(f'{key}目录计数或文件类型不符合正式测试集：{len(names)}')
    rows = []
    for sigma in (15, 25, 50):
        for i, name in enumerate(orders['去噪']):
            path = noise_dir / name
            rows.append({'组别': f'去噪_σ{sigma}', '任务': '去噪', 'σ': sigma,
                         '组内序号': i + 1, '输入原文件': str(path), 'GT原文件': str(path)})
    for task, folder, key in [('去雨', rain_dir, '去雨_Rain100L'), ('去雾', haze_dir, '去雾_SOTS户外')]:
        for i, name in enumerate(orders[task]):
            gt_name = name.replace('rain-', 'norain-', 1) if task == '去雨' else name.split('_')[0] + '.png'
            gt = DATA / task / '测试/清晰图' / gt_name
            rows.append({'组别': key, '任务': task, 'σ': 0, '组内序号': i + 1,
                         '输入原文件': str(folder / name), 'GT原文件': str(gt)})
    for i, row in enumerate(rows):
        row['全局序号'] = i + 1
        row['样本标识'] = f'{i + 1:04d}_{Path(row["输入原文件"]).stem}'
    files = {}
    for row in rows:
        for key in ('输入原文件', 'GT原文件'):
            path = Path(row[key])
            if str(path) not in files:
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as im:
                    width, height = im.size
                    mode = im.mode
                files[str(path)] = {'SHA256': sha_file(path), '字节': path.stat().st_size,
                                    '宽': width, '高': height, '原模式': mode}
        a, b = files[row['输入原文件']], files[row['GT原文件']]
        if (a['宽'], a['高']) != (b['宽'], b['高']):
            raise ValueError(f'配对尺寸不一致：{row}')
        if min(a['宽'], a['高']) < 16:
            raise ValueError('图像小于16像素')
        row['评价宽'] = a['宽'] - a['宽'] % 16
        row['评价高'] = a['高'] - a['高'] % 16
    return {'冻结时间': now(), '目录原始顺序': orders, '样本': rows, '原文件证据': files}


def verify_manifest(manifest):
    for name, evidence in manifest['原文件证据'].items():
        path = Path(name)
        if not path.is_file() or path.stat().st_size != evidence['字节'] or sha_file(path) != evidence['SHA256']:
            raise RuntimeError(f'原始数据改变，拒绝混写：{path}')


def datasets_from_manifest(namespace, manifest):
    rows = manifest['样本']
    denoise = namespace['DenoiseTestDataset'].__new__(namespace['DenoiseTestDataset'])
    denoise.clean_ids = [r['输入原文件'].replace('\\', '/') for r in rows if r['组别'] == '去噪_σ15']
    denoise.num_clean = len(denoise.clean_ids)
    denoise.toTensor = ToTensorEquivalent()
    denoise.sigma = 15
    result = {'去噪': denoise}
    for task in ('去雨', '去雾'):
        current = [r for r in rows if r['任务'] == task]
        instance = namespace['DerainDehazeDataset'].__new__(namespace['DerainDehazeDataset'])
        instance.ids = [r['输入原文件'].replace('\\', '/') for r in current]
        instance.length = len(current)
        instance.task_idx = 0 if task == '去雨' else 1
        instance.toTensor = ToTensorEquivalent()
        instance.addnoise = False
        instance.sigma = None
        mapping = {r['输入原文件'].replace('\\', '/'): r['GT原文件'].replace('\\', '/') for r in current}
        def resolve_gt(self, name, paths=mapping):
            return paths[name]
        instance._get_gt_path = MethodType(resolve_gt, instance)
        result[task] = instance
    return result


def protocol_selfcheck(namespace, manifest):
    ds = datasets_from_manifest(namespace, manifest)
    state = np.random.get_state()
    checks = {}
    try:
        for task in ('去噪', '去雨', '去雾'):
            row = next(r for r in manifest['样本'] if r['任务'] == task)
            with Image.open(row['输入原文件']) as im:
                source = np.array(im.convert('RGB'))
            h, w = source.shape[:2]
            manual = source[(h % 16)//2:(h % 16)//2+h-h%16,
                            (w % 16)//2:(w % 16)//2+w-w%16]
            assert np.array_equal(manual, namespace['crop_img'](source, base=16))
            with Image.open(row['GT原文件']) as im:
                target = namespace['crop_img'](np.array(im.convert('RGB')), base=16)
            np.random.seed(0)
            if task == '去噪':
                manual = np.clip(manual + np.random.randn(*manual.shape)*15, 0, 255).astype(np.uint8)
            np.random.seed(0)
            _, official_input, official_gt = ds[task][0]
            expected_input = torch.from_numpy(manual.transpose(2, 0, 1).copy()).float() / 255
            expected_gt = torch.from_numpy(target.transpose(2, 0, 1).copy()).float() / 255
            assert torch.equal(official_input, expected_input)
            assert torch.equal(official_gt, expected_gt)
            # 从官方 AST 指标函数得到的结果，与逐通道默认7窗SSIM平均逐值一致。
            prediction = official_gt * 0.99 + 0.002
            psnr, ssim, n = namespace['compute_psnr_ssim'](prediction[None], official_gt[None])
            pred = prediction.numpy().transpose(1, 2, 0)
            gt = official_gt.numpy().transpose(1, 2, 0)
            manual_psnr = peak_signal_noise_ratio(gt, pred, data_range=1)
            manual_ssim = np.mean([structural_similarity(gt[..., c], pred[..., c], data_range=1) for c in range(3)], dtype=np.float32)
            assert psnr == manual_psnr and float(ssim) == float(manual_ssim) and n == 1
            checks[task] = {'官方数据类输出逐元素一致': True, '官方中心裁剪逐元素一致': True,
                            '官方指标与显式逐通道7窗一致': True, '形状': list(official_input.shape)}
    finally:
        np.random.set_state(state)
    return {'状态': '通过', '时间': now(), '检查': checks,
            '说明': 'AST 直接执行官方数据类、crop_img 和 compute_psnr_ssim；路径与旧SSIM参数仅作等价兼容'}


def source_paths():
    return {'本次评价脚本.py': Path(__file__), '冻结公共工具.py': ROOT / '运行脚本/公共工具.py',
            '官方模型.py': OFFICIAL / 'net/model.py', '官方数据类.py': OFFICIAL / 'utils/dataset_utils.py',
            '官方图像工具.py': OFFICIAL / 'utils/image_utils.py', '官方指标.py': OFFICIAL / 'utils/val_utils.py',
            '官方测试入口.py': OFFICIAL / 'test.py', '官方图像保存.py': OFFICIAL / 'utils/image_io.py'}


def load_model():
    torch.manual_seed(0)
    spec = importlib.util.spec_from_file_location('paper_official_promptir', OFFICIAL / 'net/model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.PromptIR(decoder=True)
    checkpoint = torch.load(WEIGHT, map_location='cpu', weights_only=True)
    weights = checkpoint.get('state_dict', checkpoint)
    weights = {k.removeprefix('net.'): v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


def save_png(path, array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    atomic_bytes(path, buffer.getvalue())


def save_comparison(path, arrays, caption):
    panels = [Image.fromarray(a) for a in arrays]
    width, height = panels[0].size
    canvas = Image.new('RGB', (width * 3, height + 64), 'white')
    fontpath = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(fontpath), 15) if fontpath.exists() else ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for i, (panel, label) in enumerate(zip(panels, ('退化输入', '模型复原', '清晰目标'))):
        canvas.paste(panel, (i * width, 64))
        draw.text((i * width + 4, 4), label, font=font, fill='black')
    draw.text((4, 30), caption, font=font, fill='black')
    buffer = io.BytesIO()
    canvas.save(buffer, format='PNG')
    atomic_bytes(path, buffer.getvalue())


def publish_tables(output, records, total):
    rows = [r['指标'] for r in records]
    atomic_csv(output / '逐图指标.csv', rows)
    summaries, comparisons = [], []
    for group, (paper_psnr, paper_ssim) in PAPER.items():
        current = [r for r in rows if r['组别'] == group]
        if not current:
            continue
        n = 68 if group.startswith('去噪') else 100 if group.startswith('去雨') else 500
        psnr = sum(r['复原PSNR'] for r in current) / len(current)
        ssim = sum(r['复原SSIM'] for r in current) / len(current)
        state = '组内已完成' if len(current) == n else '部分结果'
        summaries.append({'组别': group, '已完成': len(current), '应完成': n, '状态': state,
                          'PSNR': psnr, 'SSIM': ssim,
                          '输入PSNR': sum(r['输入PSNR'] for r in current) / len(current),
                          '输入SSIM': sum(r['输入SSIM'] for r in current) / len(current)})
        comparisons.append({'组别': group, '样本数': len(current), '状态': state,
                            '本机PSNR': psnr, '论文PSNR': paper_psnr, 'PSNR差值': psnr-paper_psnr,
                            '本机SSIM': ssim, '论文SSIM': paper_ssim, 'SSIM差值': ssim-paper_ssim,
                            '解释': '原样报告发布权重结果；差异不通过调整数据或指标消除'})
    atomic_csv(output / '汇总指标.csv', summaries)
    atomic_csv(output / '论文对照.csv', comparisons)


def run(args):
    torch.set_num_threads(args.线程)
    torch.set_num_interop_threads(1)
    namespace = extract_official()
    if args.自检:
        manifest = enumerate_manifest()
        print(json.dumps(protocol_selfcheck(namespace, manifest), ensure_ascii=False, indent=2), flush=True)
        return
    output = Path(args.结果目录).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / '冻结测试清单.json'
    identity_path = output / '实验身份.json'
    if identity_path.exists() and not args.继续:
        raise RuntimeError('已有实验结果。恢复请显式使用 --继续；新试验请使用新的中文结果目录。')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        verify_manifest(manifest)
    else:
        if identity_path.exists():
            raise RuntimeError('实验身份存在但冻结清单缺失，拒绝覆盖')
        manifest = enumerate_manifest()
        atomic_json(manifest_path, manifest)
    all_rows = manifest['样本']
    target = len(all_rows) if args.数量 == 0 else min(args.数量, len(all_rows))
    sources = source_paths()
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'numpy', 'scipy', 'Pillow', 'scikit-image', 'einops')}
    environment_identity = {'Python': sys.version, '解释器': sys.executable,
                            '系统': platform.platform(), '依赖版本': versions,
                            'Torch默认dtype': str(torch.get_default_dtype()),
                            'MKLDNN启用': bool(torch.backends.mkldnn.enabled),
                            'Torch线程': torch.get_num_threads(),
                            'Torch并行线程': torch.get_num_interop_threads()}
    identity = {'协议': PROTOCOL, '数量限制': args.数量, '线程': args.线程,
                '运行环境身份': environment_identity,
                '源码SHA256': {name: sha_file(path) for name, path in sources.items()},
                '权重': {'路径': str(WEIGHT), 'SHA256': sha_file(WEIGHT), '字节': WEIGHT.stat().st_size},
                '测试清单SHA256': sha_file(manifest_path)}
    identity['实验身份SHA256'] = digest_json(identity)
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise RuntimeError('代码、权重、线程、数量或数据清单身份改变，拒绝混写')
    else:
        atomic_json(identity_path, identity)
        for name, source in sources.items():
            destination = output / '源码快照' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    selfcheck = protocol_selfcheck(namespace, manifest)
    atomic_json(output / '协议自检.json', selfcheck)
    try:
        commit = subprocess.check_output(['git', '-C', str(OFFICIAL), 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        commit = '无法读取；已记录源码SHA256'
    environment = {'启动时间': now(), 'Python': sys.version,
        '解释器': sys.executable, '系统': platform.platform(), '依赖版本': versions,
        'CPU线程': args.线程, '官方提交': commit, '启动命令参数': sys.argv,
        '实验身份SHA256': identity['实验身份SHA256'], '协议': PROTOCOL,
        '保存说明': '逐图完整保存精确输入PNG、GT PNG、复原PNG及指标实际使用的HWC float32 NPY；PNG仅用于展示，复算应读取NPY。'}
    if not (output / '运行环境与协议.json').exists():
        atomic_json(output / '运行环境与协议.json', environment)
    atomic_json(output / '启动历史' / f'{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.json', environment)
    datasets = datasets_from_manifest(namespace, manifest)
    records = []
    # 只有完成记录JSON原子提交后，该样本才计入完成；中断产生的其他文件可安全重写。
    for row in all_rows[:target]:
        path = output / '逐图结果' / row['组别'] / row['样本标识'] / '完成记录.json'
        if not path.exists():
            break
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['实验身份SHA256'] != identity['实验身份SHA256'] or record['样本'] != row:
            raise RuntimeError(f'样本身份改变：{path}')
        for rel, evidence in record['保存文件'].items():
            artifact = output / rel
            if not artifact.is_file() or artifact.stat().st_size != evidence['字节'] or sha_file(artifact) != evidence['SHA256']:
                raise RuntimeError(f'已完成结果缺失或改变：{artifact}')
        records.append(record)
    # 不允许中间缺号后却存在完成标记，避免覆盖受损实验。
    for row in all_rows[len(records):target]:
        if (output / '逐图结果' / row['组别'] / row['样本标识'] / '完成记录.json').exists():
            raise RuntimeError('完成记录存在缺号，拒绝覆盖；请核查结果文件完整性')
    completed_before = len(records)
    state = {'状态': '准备推理', 'PID': os.getpid(), '已完成': len(records), '目标': target,
             '完整任务总数': 804, '实验身份SHA256': identity['实验身份SHA256'],
             '开始时间': now(), '最后更新时间': now(), '当前样本': '',
             '预计剩余秒': None, '已累计推理秒': sum(r['指标']['推理秒'] for r in records),
             '结果目录': str(output), '暂停方法': '在结果目录创建 请求暂停.txt；当前图像保存后暂停。用同命令加 --继续 恢复前请删除该文件。'}
    mutex = threading.Lock()
    stop = threading.Event()
    def publish_state(**updates):
        with mutex:
            state.update(updates)
            state['最后更新时间'] = now()
            state['进程运行秒'] = time.perf_counter() - process_start
            atomic_json(output / '实时状态.json', state)
    process_start = time.perf_counter()
    def heartbeat():
        while not stop.wait(15):
            publish_state()
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    publish_tables(output, records, target)
    np.random.seed(0)
    model = None
    try:
        for index, row in enumerate(all_rows[:target]):
            ds = datasets[row['任务']]
            if row['任务'] == '去噪':
                ds.set_sigma(row['σ'])
            # 已完成项也执行此步，完全重放全局 NumPy 随机流。
            _, inp_chw, gt_chw = ds[row['组内序号'] - 1]
            if index < completed_before:
                continue
            if (output / '请求暂停.txt').exists():
                publish_state(状态='已暂停', 当前样本='')
                print(f'已在图像边界暂停：{len(records)}/{target}', flush=True)
                return
            publish_state(状态='正在加载模型' if model is None else '正在推理', 当前样本=row['样本标识'], 当前组别=row['组别'])
            if model is None:
                model = load_model()
                publish_state(状态='正在推理', 模型参数=sum(p.numel() for p in model.parameters()))
            start = time.perf_counter()
            with torch.inference_mode():
                prediction = model(inp_chw.unsqueeze(0))
                psnr, ssim, _ = namespace['compute_psnr_ssim'](prediction, gt_chw.unsqueeze(0))
                input_psnr, input_ssim, _ = namespace['compute_psnr_ssim'](inp_chw.unsqueeze(0), gt_chw.unsqueeze(0))
                restored = prediction.clamp(0, 1)[0].detach().cpu().numpy().transpose(1, 2, 0).copy()
            inference_time = time.perf_counter() - start
            if restored.dtype != np.float32 or not np.isfinite(restored).all():
                raise RuntimeError('复原输出不是有限float32，停止并保留已完成结果')
            sample_dir = output / '逐图结果' / row['组别'] / row['样本标识']
            sample_dir.mkdir(parents=True, exist_ok=True)
            inp_rgb = inp_chw.numpy().transpose(1, 2, 0)
            gt_rgb = gt_chw.numpy().transpose(1, 2, 0)
            # 输入/GT来自uint8，round仅恢复原始字节；模型PNG按官方floor保存。
            inp_u8 = np.rint(inp_rgb * 255).astype(np.uint8)
            gt_u8 = np.rint(gt_rgb * 255).astype(np.uint8)
            restored_u8 = np.clip(restored * 255, 0, 255).astype(np.uint8)
            npy_buffer = io.BytesIO()
            np.save(npy_buffer, restored, allow_pickle=False)
            atomic_bytes(sample_dir / '复原_float32.npy', npy_buffer.getvalue())
            save_png(sample_dir / '退化输入.png', inp_u8)
            save_png(sample_dir / '清晰目标.png', gt_u8)
            save_png(sample_dir / '模型复原.png', restored_u8)
            saved = [sample_dir / name for name in ('复原_float32.npy', '退化输入.png', '清晰目标.png', '模型复原.png')]
            if row['组内序号'] <= 3:
                comparison = output / '汇报对比图' / row['组别'] / (row['样本标识'] + '.png')
                save_comparison(comparison, (inp_u8, restored_u8, gt_u8),
                                f"{row['组别']}  PSNR {psnr:.4f} dB  SSIM {ssim:.6f}")
                saved.append(comparison)
            metric = {'全局序号': row['全局序号'], '组别': row['组别'], '组内序号': row['组内序号'],
                      '样本标识': row['样本标识'], '输入原文件': row['输入原文件'], 'GT原文件': row['GT原文件'],
                      '评价宽': row['评价宽'], '评价高': row['评价高'],
                      '输入PSNR': float(input_psnr), '输入SSIM': float(input_ssim),
                      '复原PSNR': float(psnr), '复原SSIM': float(ssim), '推理秒': inference_time,
                      '完成时间': now(), '结果相对目录': str(sample_dir.relative_to(output))}
            record = {'实验身份SHA256': identity['实验身份SHA256'], '样本': row, '指标': metric,
                      '指标源': '未经PNG量化的clamp后float32，见复原_float32.npy',
                      '保存文件': {str(p.relative_to(output)): {'SHA256': sha_file(p), '字节': p.stat().st_size} for p in saved}}
            atomic_json(sample_dir / '完成记录.json', record)
            records.append(record)
            publish_tables(output, records, target)
            elapsed = sum(r['指标']['推理秒'] for r in records)
            publish_state(状态='正在推理', 已完成=len(records), 已累计推理秒=elapsed,
                          预计剩余秒=(target-len(records))*elapsed/len(records), 最近指标=metric)
            print(f"[{len(records)}/{target}] {row['组别']} {row['样本标识']} PSNR={psnr:.6f} SSIM={ssim:.8f} {inference_time:.1f}s", flush=True)
            del prediction, restored
        publish_state(状态='完整评价已完成' if target == 804 else '冒烟评价已完成', 当前样本='', 预计剩余秒=0, 完成时间=now())
        atomic_json(output / '完成核验.json', {'状态': '完整评价已完成' if target == 804 else '冒烟评价已完成',
            '样本数': len(records), '目标': target, '实验身份SHA256': identity['实验身份SHA256'],
            '时间': now(), '说明': '所有已完成样本均含输入PNG、GTPNG、复原PNG、float32NPY、指标和文件SHA256；均值见汇总指标.csv'})
        print(f'评价结束：{len(records)}/{target}，结果：{output}', flush=True)
    except BaseException:
        publish_state(状态='评价异常退出', 错误=traceback.format_exc())
        raise
    finally:
        stop.set()
        worker.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--结果目录', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--线程', type=int, default=8)
    parser.add_argument('--继续', action='store_true')
    parser.add_argument('--数量', type=int, default=0, help='0为全部804；正整数仅执行前N张，必须另建冒烟结果目录')
    parser.add_argument('--自检', action='store_true', help='只核验官方协议逐元素等价，不加载模型、不推理、不写结果')
    parser.add_argument('--完成后脚本', default='', help='评价成功结束后用同一Python调用该脚本并传递 --结果目录')
    args = parser.parse_args()
    if args.数量 < 0 or args.线程 < 1:
        parser.error('数量必须非负，线程必须为正')
    if args.自检:
        run(args)
        return
    output = Path(args.结果目录).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '运行锁.json'
    if lock.exists():
        previous = json.loads(lock.read_text(encoding='utf-8'))
        if process_alive(previous['PID']):
            raise RuntimeError(f"评价进程仍在运行，拒绝重复启动：PID {previous['PID']}")
        lock.unlink()
    # 独占创建避免两个启动操作同时写同一结果目录。
    with lock.open('x', encoding='utf-8') as f:
        json.dump({'PID': os.getpid(), '开始时间': now()}, f, ensure_ascii=False)
    try:
        run(args)
    finally:
        if lock.exists():
            saved = json.loads(lock.read_text(encoding='utf-8'))
            if saved['PID'] == os.getpid():
                lock.unlink()
    status_file = output / '实时状态.json'
    if args.完成后脚本 and status_file.exists():
        state = json.loads(status_file.read_text(encoding='utf-8'))
        if state['状态'] in ('完整评价已完成', '冒烟评价已完成'):
            try:
                subprocess.run([sys.executable, str(Path(args.完成后脚本).resolve()),
                                '--结果目录', str(output)], check=True)
                atomic_json(output / '汇报生成状态.json', {'状态': '汇报已生成', '时间': now(),
                            '脚本': str(Path(args.完成后脚本).resolve())})
            except Exception:
                # 汇报生成失败不改变已经完成的评价，不触发重新推理。
                error = traceback.format_exc()
                atomic_json(output / '汇报生成状态.json', {'状态': '评价已完成，汇报生成失败',
                            '时间': now(), '错误': error, '脚本': str(Path(args.完成后脚本).resolve())})
                print(error, file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
