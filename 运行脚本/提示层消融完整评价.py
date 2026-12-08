"""B/C最终20000步提示层消融完整评价；复用冻结官方核心及A的同样本对齐流程。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('selftrained_frozen_evaluation_core', ROOT / '运行脚本/论文协议完整评价.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

GROUP = None
GROUP_SETTINGS = {'B': ('仅深层提示', [3]), 'C': ('仅浅层提示', [1])}
ACTIVE_OUTPUT = None
_prompt_audit = None
DEFAULT_OUTPUT = None
BASELINE = core.RESOURCE / '论文指标复现/2026年10月12日_官方协议完整评价'
WEIGHT = CONFIG = TRAIN_RECORD = None
_original_sources = core.source_paths
_original_datasets = core.datasets_from_manifest
_original_publish = core.publish_tables
_baseline_manifest = None
_baseline_records = {}
_provenance = None
_aligned = set()
ATOMIC_RETRY_DELAYS = (.02, .04, .08, .16, .32, .5, .5, .5, .5, .5, .5, .5, .5, .5)


def atomic_bytes_retry(path, value):
    """只对Windows短暂共享/访问锁重试替换；写入内容及原子提交语义不变。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    try:
        with temp.open('wb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(len(ATOMIC_RETRY_DELAYS) + 1):
            try:
                os.replace(temp, path)
                return
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == len(ATOMIC_RETRY_DELAYS):
                    raise
                time.sleep(ATOMIC_RETRY_DELAYS[attempt])
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            # 清理失败不得遮蔽真正写入异常，原目标一直保留到成功替换。
            pass


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def prepare():
    """核对最终断点训练身份及已完成基线；任何不一致直接拒绝启动。"""
    global _baseline_manifest, _baseline_records, _provenance
    baseline_identity = read_json(BASELINE / '实验身份.json')
    completion = read_json(BASELINE / '完成核验.json')
    if completion.get('状态') != '完整评价已完成' or completion.get('样本数') != 804 or completion.get('目标') != 804:
        raise RuntimeError('官方预训练基线未完成804项，无法执行同协议比较')
    if completion['实验身份SHA256'] != baseline_identity['实验身份SHA256']:
        raise RuntimeError('官方基线完成身份不一致')
    manifest_path = BASELINE / '冻结测试清单.json'
    if core.sha_file(manifest_path) != baseline_identity['测试清单SHA256']:
        raise RuntimeError('官方基线冻结测试清单被改变')
    _baseline_manifest = read_json(manifest_path)
    # 核心保存采用同一序列化方法，确保新测试清单与基线完全同字节。
    encoded = json.dumps(_baseline_manifest, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    if encoded != manifest_path.read_bytes():
        raise RuntimeError('清单序列化与基线不同，拒绝形成不同的测试身份')
    counts = {g: 0 for g in core.PAPER}
    for row in _baseline_manifest['样本']:
        record = read_json(BASELINE / '逐图结果' / row['组别'] / row['样本标识'] / '完成记录.json')
        if record['样本'] != row or record['实验身份SHA256'] != baseline_identity['实验身份SHA256']:
            raise RuntimeError(f'官方基线样本记录身份不一致：{row["样本标识"]}')
        _baseline_records[row['样本标识']] = record
        counts[row['组别']] += 1
    if list(counts.values()) != [68, 68, 68, 100, 500]:
        raise RuntimeError(f'官方基线组别计数不正确：{counts}')
    cfg = read_json(CONFIG)
    manifest_train = Path(cfg['数据清单'])
    if not manifest_train.is_absolute():
        manifest_train = ROOT / manifest_train
    expected_identity = {
        '配置SHA256': core.sha_file(CONFIG), '数据清单SHA256': core.sha_file(manifest_train),
        '训练脚本SHA256': core.sha_file(ROOT / '运行脚本/正式分段训练.py'),
        '公共工具SHA256': core.sha_file(ROOT / '运行脚本/公共工具.py'),
        '官方模型SHA256': core.sha_file(core.OFFICIAL / 'net/model.py'),
    }
    if expected_identity != read_json(TRAIN_RECORD / '身份校验.json'):
        raise RuntimeError('当前训练源码/配置/清单不符合训练时身份')
    # weights_only=True；检查保存的训练身份，不加载可执行 pickle 对象。
    checkpoint = core.torch.load(WEIGHT, map_location='cpu', weights_only=True)
    if checkpoint.get('global_step') != 20000 or checkpoint.get('累计训练步数') != 20000:
        raise RuntimeError('指定权重不是最终20000步断点')
    if checkpoint.get('配置') != cfg or checkpoint.get('身份校验') != expected_identity:
        raise RuntimeError('断点的训练身份或配置不一致')
    if cfg.get('实验编号') != f'正式训练_{GROUP}_{GROUP_SETTINGS[GROUP][0]}' or cfg.get('启用提示层') != GROUP_SETTINGS[GROUP][1] or cfg.get('初始化') != '随机初始化，完整官方PromptIR':
        raise RuntimeError('组别、提示设置或初始化与冻结训练配置不符')
    metadata = read_json(TRAIN_RECORD / '运行元数据.json')
    if metadata.get('状态') != '预算训练结束' or metadata.get('实际训练步数') != 20000:
        raise RuntimeError('训练记录未确认最终20000步完成')
    train_manifest = read_json(manifest_train)
    _provenance = {
        '模型标签': f'本机{GROUP}组{GROUP_SETTINGS[GROUP][0]}：随机初始化训练20000步最终断点',
        '组别': GROUP, '启用提示层': cfg['启用提示层'],
        '消融定义': '禁用提示生成输出置零；保留交互和降维层及完整模型参数结构',
        '来源说明': '本机随机初始化训练模型；不是官方预训练权重，不代表论文原始训练预算或充分收敛',
        '权重': {'路径': str(WEIGHT), 'SHA256': core.sha_file(WEIGHT), '字节': WEIGHT.stat().st_size},
        'global_step': int(checkpoint['global_step']), '累计训练步数': int(checkpoint['累计训练步数']),
        '配置': cfg, '训练身份校验': expected_identity, '训练状态': metadata['状态'],
        '训练样本数': {task: len(rows) for task, rows in train_manifest['训练'].items()},
        '权重保存Unix时间': checkpoint['保存Unix时间'],
        '训练累计秒': checkpoint['累计训练秒'],
        '官方预训练基线': {'结果目录': str(BASELINE), '实验身份SHA256': baseline_identity['实验身份SHA256'],
                            '测试清单SHA256': baseline_identity['测试清单SHA256'], '完成样本数': 804},
        '输入对齐': '每次调用官方Dataset后逐样本构造PNG，输入和GT均与官方基线已保存PNG的SHA256一致才推理；去噪全局随机流按冻结顺序重放',
    }
    del checkpoint
    core.WEIGHT = WEIGHT
    core.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    core.PROTOCOL = copy.deepcopy(core.PROTOCOL)
    core.PROTOCOL['模型'] = f'官方完整PromptIR(decoder=True)，{GROUP}组提示输出设置{cfg["启用提示层"]}，严格载入最终20000步断点'
    core.PROTOCOL['局限'] = '本机CPU有限预算训练的独立测试；不能宣称复现论文训练；官方预训练仅作为同协议基线'
    core.PROTOCOL['本机模型来源'] = _provenance
    core.PROTOCOL['文件写入'] = '原子写入后fsync，再os.replace；仅Windows PermissionError 5/32/33短暂共享或访问锁有限退避重试，最多15次，总等待5.12秒；其他异常立即失败；不改变数据、随机流、模型或指标计算'


def source_paths():
    paths = _original_sources()
    paths.update({'提示层消融完整评价.py': Path(__file__), '训练配置.json': CONFIG,
                  '训练数据清单.json': ROOT / _provenance['配置']['数据清单'],
                  '正式训练脚本.py': ROOT / '运行脚本/正式分段训练.py',
                  '训练身份校验.json': TRAIN_RECORD / '身份校验.json',
                  '官方基线实验身份.json': BASELINE / '实验身份.json'})
    return paths


def frozen_manifest():
    return copy.deepcopy(_baseline_manifest)


class AlignedDataset:
    """不改官方数据类，在调用后检查本轮输入/GT与官方基线完全相同。"""
    def __init__(self, dataset, task, manifest):
        self.dataset, self.task = dataset, task
        self.rows = {(r['组别'], r['组内序号'] - 1): r for r in manifest['样本'] if r['任务'] == task}

    def set_sigma(self, sigma):
        self.dataset.set_sigma(sigma)

    def __getitem__(self, index):
        result = self.dataset[index]
        group = f'去噪_σ{self.dataset.sigma}' if self.task == '去噪' else ('去雨_Rain100L' if self.task == '去雨' else '去雾_SOTS户外')
        row = self.rows[(group, index)]
        record = _baseline_records[row['样本标识']]
        for tensor, filename in zip(result[1:], ('退化输入.png', '清晰目标.png')):
            arr = core.np.rint(tensor.numpy().transpose(1, 2, 0) * 255).astype(core.np.uint8)
            buffer = io.BytesIO()
            core.Image.fromarray(arr).save(buffer, format='PNG')
            rel = str(Path('逐图结果') / group / row['样本标识'] / filename)
            evidence = record['保存文件'][rel]
            actual = hashlib.sha256(buffer.getvalue()).hexdigest()
            if actual != evidence['SHA256'] or len(buffer.getvalue()) != evidence['字节']:
                raise RuntimeError(f'新测试输入/GT未与官方基线对齐：{row["样本标识"]}/{filename}')
            baseline_file = BASELINE / rel
            if baseline_file.stat().st_size != evidence['字节'] or core.sha_file(baseline_file) != evidence['SHA256']:
                raise RuntimeError(f'官方基线输入/GT被改变：{baseline_file}')
        _aligned.add(row['样本标识'])
        return result


def datasets_from_manifest(namespace, manifest):
    return {task: AlignedDataset(dataset, task, manifest)
            for task, dataset in _original_datasets(namespace, manifest).items()}


def publish_tables(output, records, total):
    _original_publish(output, records, total)
    path = output / '论文对照.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(core.csv.DictReader(stream))
        for row in rows:
            row['解释'] = '本机随机初始化训练20000步模型；与论文差异仅供参考；公平比较见同协议官方预训练对照'
        core.atomic_csv(path, rows)


def memory_mb():
    if os.name != 'nt':
        return {'工作集MB': None, '峰值工作集MB': None}
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [(key, ctypes.c_size_t) for key in
                    ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
                     'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
    value = Counters()
    value.cb = ctypes.sizeof(value)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'工作集MB': value.WorkingSetSize / 1024**2, '峰值工作集MB': value.PeakWorkingSetSize / 1024**2,
            '私有内存MB': value.PrivateUsage / 1024**2}


def sample_benchmark(args):
    """五组各首张整图真实推理；依旧重放此前全部去噪流，独立目录保存。"""
    output = Path(args.结果目录).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / '抽样测速报告.json').exists():
        raise RuntimeError('抽样测速结果已存在，请另选目录，拒绝覆盖')
    core.torch.set_num_threads(args.线程)
    core.torch.set_num_interop_threads(1)
    namespace = core.extract_official()
    manifest = frozen_manifest()
    core.verify_manifest(manifest)
    # 原核心自检会分别 seed(0)，该过程用原数据类；正式流以下重新单次seed。
    check = core.protocol_selfcheck(namespace, manifest)
    datasets = datasets_from_manifest(namespace, manifest)
    before = core.sha_file(WEIGHT)
    loading = time.perf_counter()
    model = core.load_model()
    load_seconds = time.perf_counter() - loading
    core.np.random.seed(0)
    results = []
    for row in manifest['样本']:
        ds = datasets[row['任务']]
        if row['任务'] == '去噪':
            ds.set_sigma(row['σ'])
        _, inp, gt = ds[row['组内序号'] - 1]
        if row['组内序号'] != 1:
            continue
        begin = time.perf_counter()
        with core.torch.inference_mode():
            pred = model(inp[None])
            psnr, ssim, _ = namespace['compute_psnr_ssim'](pred, gt[None])
            restored = pred.clamp(0, 1)[0].numpy().transpose(1, 2, 0).copy()
        elapsed = time.perf_counter() - begin
        if restored.dtype != core.np.float32 or not core.np.isfinite(restored).all():
            raise RuntimeError('五组真实推理出现非有限输出')
        sample = output / row['组别']
        sample.mkdir(parents=True, exist_ok=True)
        buffer = io.BytesIO()
        core.np.save(buffer, restored, allow_pickle=False)
        core.atomic_bytes(sample / '复原_float32.npy', buffer.getvalue())
        a = core.np.rint(inp.numpy().transpose(1, 2, 0) * 255).astype(core.np.uint8)
        b = (restored * 255).clip(0, 255).astype(core.np.uint8)
        c = core.np.rint(gt.numpy().transpose(1, 2, 0) * 255).astype(core.np.uint8)
        core.save_comparison(sample / '整图抽样对比.png', (a, b, c), f'本机20000步抽样 {row["组别"]} PSNR={psnr:.4f} SSIM={ssim:.6f}')
        result = {'组别': row['组别'], '样本标识': row['样本标识'], '评价宽': row['评价宽'], '评价高': row['评价高'],
                  'PSNR': float(psnr), 'SSIM': float(ssim), '推理秒': elapsed, **memory_mb()}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del pred, restored
        if len(results) == 5:
            break
    after = core.sha_file(WEIGHT)
    report = {'状态': 'PASS', '时间': core.now(), '模型来源': _provenance,
              '官方协议自检': check, '五组整图抽样': results, '模型加载秒': load_seconds,
              '输入GT与官方基线逐PNG字节一致数': len(_aligned), '权重测试前后SHA256一致': before == after,
              '权重SHA256': after, '范围说明': '五组各首张整图的启动验证和测速；不是804项完整测试结果'}
    if before != after:
        raise RuntimeError('抽样前后权重改变')
    core.atomic_json(output / '抽样测速报告.json', report)
    core.atomic_csv(output / '五组整图抽样指标.csv', results)
    print(f'五组整图抽样PASS，结果：{output}', flush=True)



def configure(group):
    global GROUP, WEIGHT, CONFIG, TRAIN_RECORD, DEFAULT_OUTPUT
    GROUP = group
    name = f'正式训练_{group}_{GROUP_SETTINGS[group][0]}'
    WEIGHT = core.RESOURCE / '模型权重/正式分段训练' / name / '最新断点.pth'
    CONFIG = ROOT / '05_实验结果/配置' / (name + '.json')
    TRAIN_RECORD = ROOT / '05_实验结果/记录' / name
    DEFAULT_OUTPUT = core.RESOURCE / '本机两万步模型测试' / f'2026年10月18日_{group}组20000步_完整评价'


def load_ablation_model():
    """重建原训练的提示输出hook；权重不携带hook，不能用默认全提示加载器。"""
    global _prompt_audit
    from 公共工具 import make_model
    cfg = read_json(CONFIG)
    with WEIGHT.open('rb') as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
        stream.seek(0)
        checkpoint = core.torch.load(stream, map_location='cpu', weights_only=True)
    if hasher.hexdigest() != _provenance['权重']['SHA256']:
        raise RuntimeError('模型加载前权重改变，拒绝推理')
    if checkpoint.get('配置') != cfg or checkpoint.get('global_step') != 20000:
        raise RuntimeError('加载的断点配置/步数改变')
    model = make_model(tuple(cfg['启用提示层']), int(cfg['随机种子'])).cpu().float()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    del checkpoint
    model.eval()
    observed = {}
    handles = []
    for level in (1, 2, 3):
        expected = 0 if level in cfg['启用提示层'] else 1
        if len(getattr(model, f'prompt{level}')._forward_hooks) != expected:
            raise RuntimeError(f'prompt{level}关闭hook数量不符')
        def observe(module, inputs, output, level=level):
            observed[level] = {'非零元素': int(core.torch.count_nonzero(output).item()),
                               '输出形状': list(output.shape),
                               '全部为有限数': bool(core.torch.isfinite(output).all().item())}
        handles.append(getattr(model, f'prompt{level}').register_forward_hook(observe))
    try:
        with core.torch.inference_mode():
            prediction = model(core.torch.zeros(1, 3, 32, 32))
        if not core.torch.isfinite(prediction).all().item() or len(observed) != 3:
            raise RuntimeError('提示核验前向失败')
        for level, info in observed.items():
            if not info['全部为有限数'] or ((info['非零元素'] > 0) != (level in cfg['启用提示层'])):
                raise RuntimeError(f'prompt{level}实际输出与启用设置不符：{info}')
    finally:
        for handle in handles:
            handle.remove()
    _prompt_audit = {'状态': 'PASS', '时间': core.now(), '组别': GROUP,
                    '启用提示层': cfg['启用提示层'], '实际提示输出': observed,
                    '模型权重SHA256': hasher.hexdigest(), '加载': 'strict=True',
                    '说明': '32x32零输入仅核验各层输出开关，指标仍按官方整图协议计算'}
    if ACTIVE_OUTPUT is not None:
        core.atomic_json(ACTIVE_OUTPUT / '提示层核验.json', _prompt_audit)
    return model


def main():
    global ACTIVE_OUTPUT
    group_parser = argparse.ArgumentParser(add_help=False)
    group_parser.add_argument('--组别', required=True, choices=('B', 'C'))
    group_args, remaining = group_parser.parse_known_args()
    configure(group_args.组别)
    sys.argv = [sys.argv[0]] + remaining
    core.load_model = load_ablation_model
    core.atomic_bytes = atomic_bytes_retry
    prepare()
    core.source_paths = source_paths
    core.enumerate_manifest = frozen_manifest
    # protocol_selfcheck会使用seed(0)的独立首图，应当用原Dataset自检，正式调用才逐项核对基线。
    original_check = core.protocol_selfcheck
    def protocol_selfcheck(namespace, manifest):
        patched = core.datasets_from_manifest
        core.datasets_from_manifest = _original_datasets
        try:
            return original_check(namespace, manifest)
        finally:
            core.datasets_from_manifest = patched
    core.protocol_selfcheck = protocol_selfcheck
    core.datasets_from_manifest = datasets_from_manifest
    core.publish_tables = publish_tables
    if '--抽样测速' in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--抽样测速', action='store_true')
        parser.add_argument('--结果目录', default=str(DEFAULT_OUTPUT.parent / f'2026年10月18日_{GROUP}组启动核验_五组整图'))
        parser.add_argument('--线程', type=int, default=8)
        args = parser.parse_args()
        if args.线程 < 1:
            parser.error('线程必须为正数')
        ACTIVE_OUTPUT = Path(args.结果目录).resolve()
        protected = [BASELINE.resolve(), (core.RESOURCE / '本机两万步模型测试/2026年10月12日_A组20000步_完整评价').resolve()]
        if any(ACTIVE_OUTPUT == p or ACTIVE_OUTPUT.is_relative_to(p) for p in protected):
            raise RuntimeError('禁止向A组或官方预训练结果目录写入B/C抽样结果')
        sample_benchmark(args)
        return
    # 与核心CLI一致；记录来源后再进入核心独占锁、原子提交和续跑身份校验。
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--结果目录', default=str(DEFAULT_OUTPUT))
    pre_args, _ = parser.parse_known_args()
    output = Path(pre_args.结果目录).resolve()
    ACTIVE_OUTPUT = output
    protected = [BASELINE.resolve(), (core.RESOURCE / '本机两万步模型测试/2026年10月12日_A组20000步_完整评价').resolve()]
    if any(output == p or output.is_relative_to(p) for p in protected):
        raise RuntimeError('禁止向A组或官方预训练结果目录写入B/C结果')
    if '--自检' not in sys.argv:
        source = output / '模型来源.json'
        if source.exists() and read_json(source) != _provenance:
            raise RuntimeError('已有模型来源与当前最终断点不一致，拒绝覆盖')
        core.atomic_json(source, _provenance)
    core.main()
    status = output / '实时状态.json'
    if status.exists():
        core.atomic_json(output / '输入对齐核验.json', {'时间': core.now(), '本次运行对齐样本数': len(_aligned),
            '全部输入GT均对齐': True, '官方基线目录': str(BASELINE),
            '说明': '逐样本比较Dataset输出PNG字节与官方基线保存证据；续跑已完成项也重放核验。本次运行数量可能因续跑而包含已完成样本。'})


if __name__ == '__main__':
    main()
