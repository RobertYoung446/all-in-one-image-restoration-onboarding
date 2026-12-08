"""只读重算正式评价身份，对比两种子进程启动方式；不运行模型、不改旧成果。"""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('E:/图像复原实验资源/论文指标复现/2026年10月12日_官方协议完整评价')


def probe():
    source = ROOT / '运行脚本/论文协议完整评价.py'
    spec = importlib.util.spec_from_file_location('evaluation_identity_probe', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = json.loads((OUTPUT / '实验身份.json').read_text(encoding='utf-8'))
    module.torch.set_num_threads(8)
    module.torch.set_num_interop_threads(1)
    import platform
    versions = {name: module.importlib.metadata.version(name) for name in
                ('torch', 'numpy', 'scipy', 'Pillow', 'scikit-image', 'einops')}
    identity = {
        '协议': module.PROTOCOL, '数量限制': 0, '线程': 8,
        '运行环境身份': {
            'Python': sys.version, '解释器': sys.executable,
            '系统': platform.platform(), '依赖版本': versions,
            'Torch默认dtype': str(module.torch.get_default_dtype()),
            'MKLDNN启用': bool(module.torch.backends.mkldnn.enabled),
            'Torch线程': module.torch.get_num_threads(),
            'Torch并行线程': module.torch.get_num_interop_threads(),
        },
        '源码SHA256': {name: module.sha_file(path) for name, path in module.source_paths().items()},
        '权重': {'路径': str(module.WEIGHT), 'SHA256': module.sha_file(module.WEIGHT),
                 '字节': module.WEIGHT.stat().st_size},
        '测试清单SHA256': module.sha_file(OUTPUT / '冻结测试清单.json'),
    }
    identity['实验身份SHA256'] = module.digest_json(identity)
    differences = []

    def compare(a, b, path=''):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                compare(a.get(key), b.get(key), path + '/' + key)
        elif a != b:
            differences.append({'字段': path, '冻结值': a, '探针值': b})

    compare(old, identity)
    return {'身份完全一致': old == identity, '差异': differences,
            '冻结身份SHA256': old['实验身份SHA256'],
            '探针身份SHA256': identity['实验身份SHA256'],
            '解释器': sys.executable, '系统版本报告': identity['运行环境身份']['系统'],
            '实际运行评价': False}


def main():
    if '--子探针' in sys.argv:
        print(json.dumps(probe(), ensure_ascii=True))
        return
    results = {'核查时间': time.strftime('%Y-%m-%d %H:%M:%S %z'),
               '说明': '读取正式源码、权重和清单重算身份。仅核查身份，不执行评价，不修改旧记录。',
               '子进程测试': []}
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    for name, flags in [('旧控制器_CREATE_NO_WINDOW', subprocess.CREATE_NO_WINDOW),
                        ('新控制器_继承启动环境', 0)]:
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--子探针'],
                                 cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, creationflags=flags)
        raw, _ = child.communicate(timeout=90)
        text = raw.decode('utf-8', errors='replace')
        entry = {'方式': name, 'creationflags': flags, '退出码': child.returncode}
        try:
            entry.update(json.loads(text))
        except json.JSONDecodeError:
            entry['原始输出'] = text
        results['子进程测试'].append(entry)
    destination = OUTPUT / '控制台修复记录/启动身份探针.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=True))
    print('REPORT=' + str(destination))


if __name__ == '__main__':
    main()
