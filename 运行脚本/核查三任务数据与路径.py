"""只读核查数据与路径，输出独立审计记录；不运行训练或推理。"""
from collections import Counter
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path(os.environ.get('IR_RESOURCE_ROOT', 'E:/图像复原实验资源'))
DATA = RESOURCES / '实验数据'
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp'}


def resolve(value):
    value = str(value).replace('\\', '/')
    prefix = 'E:/图像复原实验资源/'
    return RESOURCES / value[len(prefix):] if value.startswith(prefix) else Path(value)


def images(directory):
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def main():
    start = time.monotonic()
    cfg_path = ROOT / '05_实验结果/配置/正式训练_A_全部提示.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    manifest_path = Path(cfg['数据清单'])
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    errors, dimensions = [], {}
    raw = []
    directories = [
        ('BSD400训练', '去噪/训练/BSD400'), ('WED训练', '去噪/训练/WED'),
        ('CBSD68测试', '去噪/测试/CBSD68'),
        ('RainTrainL雨图', '去雨/训练/退化图'), ('RainTrainL清晰图', '去雨/训练/清晰图'),
        ('Rain100L雨图', '去雨/测试/退化图'), ('Rain100L清晰图', '去雨/测试/清晰图'),
        ('ITS_OTS训练雾图', '去雾/训练/退化图'), ('ITS_OTS训练清晰图', '去雾/训练/清晰图'),
        ('SOTS户外雾图', '去雾/测试/退化图'), ('SOTS户外清晰图', '去雾/测试/清晰图'),
    ]
    for label, relative in directories:
        directory = DATA / relative
        try:
            paths = images(directory)
            raw.append({'数据': label, '图像文件数': len(paths), '路径': str(directory)})
        except OSError as exc:
            errors.append({'位置': str(directory), '错误': str(exc)})

    def size(value):
        path = resolve(value)
        key = str(path)
        if key not in dimensions:
            try:
                if not path.is_file():
                    raise FileNotFoundError(path)
                with Image.open(path) as im:
                    dimensions[key] = list(im.size)
            except (OSError, ValueError) as exc:
                dimensions[key] = None
                errors.append({'位置': key, '错误': str(exc)})
        return dimensions[key]

    groups = {'训练': [r for rows in manifest['训练'].values() for r in rows],
              '验证': manifest['验证'], '测试': manifest['测试']}
    counts, pairs = {}, {}
    for split, rows in groups.items():
        counts[split] = dict(Counter(row['任务'] for row in rows))
        pairs[split] = 0
        for row in rows:
            gt = size(row['清晰图'])
            if split == '训练' and gt and min(gt) < int(cfg['图块']):
                errors.append({'位置': row['清晰图'], '错误': '小于配置训练图块'})
            if row.get('退化图'):
                degraded = size(row['退化图'])
                pairs[split] += 1
                if gt != degraded:
                    errors.append({'位置': row['退化图'], '错误': '清晰图与退化图尺寸不一致'})

    # 按本机预训练入口的实际命名回退规则复核两个成对测试集。
    adapter_counts = {}
    for task in ['去雨', '去雾']:
        matched = []
        for inp in images(DATA / task / '测试/退化图'):
            gt = DATA / task / '测试/清晰图' / inp.name
            if not gt.exists():
                name = inp.name.replace('rain-', 'norain-') if task == '去雨' else inp.name.split('_')[0] + '.png'
                gt = gt.with_name(name)
            a, b = size(inp), size(gt)
            if a != b or a is None:
                errors.append({'位置': str(inp), '错误': '预训练入口配对失败'})
            matched.append((str(inp), str(gt)))
        expected = {(str(resolve(r['退化图'])), str(resolve(r['清晰图'])))
                    for r in manifest['测试'] if r['任务'] == task}
        if set(matched) != expected:
            errors.append({'位置': task, '错误': '预训练读取配对与正式测试清单不一致'})
        adapter_counts[task] = len(matched)
    actual_noise = {str(p) for p in images(DATA / '去噪/测试/CBSD68')}
    expected_noise = {str(resolve(r['清晰图'])) for r in manifest['测试'] if r['任务'] == '去噪'}
    if actual_noise != expected_noise:
        errors.append({'位置': '去噪', '错误': 'CBSD68目录与正式测试清单不一致'})
    adapter_counts['去噪清晰图'] = len(actual_noise)
    out = {
        '核查时间': datetime.now().astimezone().isoformat(timespec='seconds'),
        '状态': '通过' if not errors else '发现问题',
        '核查范围': '当前文件存在性、Pillow图像头可读性、成对尺寸、训练128图块条件、预训练命名配对与测试清单一致性；本次不重新解码全部像素或计算全部文件哈希',
        '资源根目录': str(RESOURCES), '原始下载数量': raw,
        '配置': str(cfg_path), '正式数据清单': str(manifest_path),
        '配置SHA256': hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        '清单SHA256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        '清单计数': counts, '成对样本检查数': pairs,
        '唯一图像文件检查数': len(dimensions),
        '预训练入口测试配对数': adapter_counts,
        '错误数': len(errors), '错误': errors,
        '耗时秒': round(time.monotonic()-start, 2),
        '说明': ['去噪从清晰图按sigma=15、25、50合成噪声，无需单独下载含噪副本。',
                 'SOTS户外500个退化样本可能共用清晰图；清晰文件数与配对数不是同一计数。',
                 '官方模型源码保留，中文目录路径由本机适配脚本和正式数据清单连接。'],
    }
    target = ROOT / '05_实验结果/记录/三任务准备情况核查/数据与路径核查.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
