"""构建三任务长训练清单，固定验证划分，逐图读取检查；不启动训练。"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter, defaultdict
import hashlib
import json
import subprocess
import time
import numpy as np
from PIL import Image
from scipy.fft import dctn
from 公共工具 import ROOT, DATA, dump, sha256

EXT = {'.png', '.bmp', '.jpg', '.jpeg'}
REPORT = ROOT / '04_PromptIR实验' / '正式数据清单检查.json'
MANIFEST = ROOT / '05_实验结果' / '配置' / '正式三任务_数据清单.json'
CACHE = {}
SOURCE = 'https://huggingface.co/datasets/dronefreak/RESIDE-ITS'
API = 'https://huggingface.co/api/datasets/dronefreak/RESIDE-ITS/tree/main/'
DOWNLOAD_LIMIT = 20 * 1024 * 1024


def files(folder):
    return sorted(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in EXT)


def image_info(path):
    key = str(path)
    if key in CACHE:
        return CACHE[key]
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        rgb.load()
        arr = np.asarray(rgb)
        shape = arr.shape
        if min(shape[:2]) < 128:
            raise ValueError(f'图像不足128像素，需另行确定处理方法：{path} {shape}')
        gray = np.asarray(rgb.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        coefficients = dctn(gray, type=2, norm='ortho')[:8, :8].ravel()[1:]
        bits = coefficients > np.median(coefficients)
        phash = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        thumb = np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS)).copy()
        pixel = hashlib.sha256(str(shape).encode() + arr.tobytes()).hexdigest()
    result = {'尺寸': [shape[1], shape[0]], '像素哈希': pixel, '文件SHA256': sha256(path),
              '感知哈希': phash, '缩略图': thumb}
    CACHE[key] = result
    return result


def row(gt, task, inp=None, **extra):
    result = {'任务': task, '清晰图': str(gt), '退化图': str(inp) if inp else None}
    result.update(extra)
    return result


def pairs(folder, task):
    folder = Path(folder)
    rows = []
    for inp in files(folder / '退化图'):
        if task == '去雨' and not inp.name.startswith('rain-'):
            continue
        name = inp.name
        if task == '去雨':
            name = name.replace('rain-', 'norain-', 1)
        elif task == '去雾' and not (folder / '清晰图' / name).exists():
            name = name.split('_')[0] + '.png'
        gt = folder / '清晰图' / name
        if not gt.exists():
            raise ValueError(f'配对目标不存在：{inp} -> {gt}')
        rows.append(row(gt, task, inp))
    return rows


def curl_json(url):
    cp = subprocess.run(['curl.exe', '-f', '-L', '--retry', '1', '--retry-all-errors',
                         '--connect-timeout', '10', '--max-time', '30', '-sS', url],
                        capture_output=True, timeout=70)
    if cp.returncode:
        raise RuntimeError(cp.stderr.decode('utf-8', errors='replace')[-300:])
    return json.loads(cp.stdout)


def download(item, target, budget):
    expected = item.get('lfs', {}).get('oid')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (not expected or sha256(target) == expected):
        return
    if budget[0] + item['size'] > DOWNLOAD_LIMIT:
        raise RuntimeError('ITS镜像验证下载超过20MiB预算')
    url = SOURCE + '/resolve/main/' + item['path']
    partial = target.with_suffix(target.suffix + '.下载中')
    cp = subprocess.run(['curl.exe', '-f', '-L', '--retry', '1', '--retry-all-errors',
                         '--connect-timeout', '10', '--max-time', '45', '-sS',
                         '--max-filesize', str(DOWNLOAD_LIMIT - budget[0]),
                         '-o', str(partial), url], capture_output=True, timeout=100)
    if partial.exists():
        budget[0] += partial.stat().st_size
    if cp.returncode:
        raise RuntimeError(cp.stderr.decode('utf-8', errors='replace')[-300:])
    if expected and sha256(partial) != expected:
        raise RuntimeError('ITS镜像图片与HF文件SHA256不一致')
    partial.replace(target)


def haze_validation(train, report):
    """保留原混合6000对；新增少量公开ITS镜像作监控，不接触SOTS户外测试。"""
    accepted, records = [], []
    budget = [0]
    folder = DATA / '去雾' / '独立验证镜像'
    train_infos = [image_info(r['清晰图']) for r in train]
    train_pixels = {v['像素哈希'] for v in train_infos}
    train_thumbs = np.stack([v['缩略图'] for v in train_infos])
    train_phash = [v['感知哈希'] for v in train_infos]
    try:
        clear_items = curl_json(API + 'val/clear?limit=20')
        haze_items = curl_json(API + 'val/haze?limit=80')
        by_id = {}
        for v in haze_items:
            if v.get('type') == 'file' and v['path'].endswith('.png'):
                by_id.setdefault(Path(v['path']).name.split('_')[0], v)
        for clear in clear_items:
            sid = Path(clear['path']).stem
            if sid not in by_id:
                continue
            gt = folder / '清晰图' / Path(clear['path']).name
            inp = folder / '退化图' / Path(by_id[sid]['path']).name
            record = {'镜像ID': sid, '清晰图来源': SOURCE + '/resolve/main/' + clear['path']}
            try:
                download(clear, gt, budget)
                info = image_info(gt)
                distance = [(v ^ info['感知哈希']).bit_count() for v in train_phash]
                nearest = int(np.argmin(distance))
                diff = train_thumbs.astype(np.int16) - info['缩略图'].astype(np.int16)
                mae = np.abs(diff).mean(axis=(1, 2, 3))
                nearest_pixel = int(np.argmin(mae))
                record.update({'最近训练感知距离': distance[nearest],
                               '最近感知训练图': train[nearest]['清晰图'],
                               '最小缩略图MAE_0至255': float(mae[nearest_pixel]),
                               '最近缩略图训练图': train[nearest_pixel]['清晰图'],
                               '像素哈希训练重复': info['像素哈希'] in train_pixels})
                if info['像素哈希'] in train_pixels or distance[nearest] <= 6 or mae[nearest_pixel] <= 12:
                    record['状态'] = '过滤：与训练GT相同或高度相似'
                    records.append(record)
                    continue
                download(by_id[sid], inp, budget)
                if image_info(inp)['尺寸'] != info['尺寸']:
                    raise RuntimeError('ITS镜像配对尺寸不一致')
                accepted.append(row(gt, '去雾', inp, 来源='公开ITS非官方镜像，仅用于独立训练监控',
                                    镜像ID=sid))
                record.update({'状态': '纳入训练监控验证', '退化图来源': SOURCE + '/resolve/main/' + by_id[sid]['path'],
                               '清晰图SHA256': sha256(gt), '退化图SHA256': sha256(inp)})
                records.append(record)
                if len(accepted) == 4:
                    break
            except Exception as exc:
                record['状态'] = '获取失败：' + str(exc)
                records.append(record)
                if budget[0] >= DOWNLOAD_LIMIT:
                    break
    except Exception as exc:
        records.append({'状态': '镜像接口失败：' + str(exc)})
    report['去雾独立验证镜像'] = {
        '来源': SOURCE, '下载字节': budget[0], '已纳入数量': len(accepted), '候选检查': records,
        '限制': '非官方镜像；扩展版ITS目录声明与原论文数量不同。像素及感知筛查只能过滤已检测到的相似图，不能证明所有语义场景完全独立；小验证集不代表SOTS结果。'}
    return accepted


def main():
    started = time.time()
    report = {'日期': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
              '状态': '检查中', '验证仅用于训练监控': True, '测试用于最终评价不参与权重选择': True}
    dump(REPORT, report)
    bsd = [row(p, '去噪', 来源='BSD400', 噪声集合=[15, 25, 50]) for p in files(DATA / '去噪/训练/BSD400')]
    wed = [row(p, '去噪', 来源='WED', 噪声集合=[15, 25, 50]) for p in files(DATA / '去噪/训练/WED')]
    rain = pairs(DATA / '去雨/训练', '去雨')
    haze = pairs(DATA / '去雾/训练', '去雾')
    if (len(bsd), len(wed), len(rain), len(haze)) != (400, 4744, 200, 6000):
        raise RuntimeError(f'原始训练数量变化：{len(bsd)}, {len(wed)}, {len(rain)}, {len(haze)}')

    # 固定按文件路径排序留出WED前16张；相同像素的副本也从训练剔除。
    wed_hold = wed[:16]
    wed_hashes = {image_info(r['清晰图'])['像素哈希'] for r in wed_hold}
    denoise_train = [r for r in bsd + wed[16:] if image_info(r['清晰图'])['像素哈希'] not in wed_hashes]
    dn_duplicate_excluded = [r for r in bsd + wed[16:] if image_info(r['清晰图'])['像素哈希'] in wed_hashes]
    report['去噪额外排除验证相同像素图'] = dn_duplicate_excluded
    rain_groups = defaultdict(list)
    for r in rain:
        rain_groups[image_info(r['清晰图'])['像素哈希']].append(r)
    rain_hold = []
    rain_hold_hashes = set()
    for key, group in rain_groups.items():
        if len(rain_hold) >= 8:
            break
        rain_hold.extend(group)
        rain_hold_hashes.add(key)
    rain_train = [r for r in rain if image_info(r['清晰图'])['像素哈希'] not in rain_hold_hashes]
    print(f'清单初步划分：去噪{len(denoise_train)}，去雨{len(rain_train)}，去雾{len(haze)}；开始检查全部图像', flush=True)

    train = {'去噪': denoise_train, '去雨': rain_train, '去雾': haze}
    dn_test_base = [row(p, '去噪', 来源='CBSD68') for p in files(DATA / '去噪/测试/CBSD68')]
    test = [dict(r, 噪声=sigma) for sigma in (15, 25, 50) for r in dn_test_base]
    test += pairs(DATA / '去雨/测试', '去雨') + pairs(DATA / '去雾/测试', '去雾')
    if len(dn_test_base) != 68 or Counter(r['任务'] for r in test) != {'去噪': 204, '去雨': 100, '去雾': 500}:
        raise RuntimeError('正式测试集数量不符')
    unique = {}
    for r in [v for g in train.values() for v in g] + test + wed_hold + rain_hold:
        unique[r['清晰图']] = None
        if r['退化图']:
            unique[r['退化图']] = None
    for i, path in enumerate(unique, 1):
        image_info(path)
        if i % 2000 == 0:
            print(f'已实际读取/像素哈希检查{i}/{len(unique)}张图像', flush=True)
    for r in [v for g in train.values() for v in g] + test + rain_hold:
        if r['退化图'] and image_info(r['清晰图'])['尺寸'] != image_info(r['退化图'])['尺寸']:
            raise RuntimeError('配对图像尺寸不一致：' + str(r))

    # 不同任务可能复用BSD清晰场景：同一清晰图不可一边训练一边验证/测试。
    reserved_hashes = {image_info(r['清晰图'])['像素哈希'] for r in test + wed_hold + rain_hold}
    cross_excluded = {}
    for task in ('去噪', '去雨'):
        cross_excluded[task] = [r for r in train[task] if image_info(r['清晰图'])['像素哈希'] in reserved_hashes]
        train[task] = [r for r in train[task] if image_info(r['清晰图'])['像素哈希'] not in reserved_hashes]
    haze_reserved = [r for r in haze if image_info(r['清晰图'])['像素哈希'] in reserved_hashes]
    report['跨任务验证测试GT排除训练图'] = cross_excluded
    report['跨任务排除各来源数量'] = {k: dict(Counter(r.get('来源', k) for r in v)) for k, v in cross_excluded.items()}
    if haze_reserved:
        report.update({'状态': '失败：去雾训练GT与验证或测试重叠', '去雾重叠': haze_reserved})
        dump(REPORT, report)
        raise RuntimeError('去雾6000中发现验证或测试重叠，需重新确定去雾数据协议')
    report['去雾6000与最终测试GT像素重叠数量'] = 0
    print('已剔除跨任务验证/测试GT重复：' + str({k: len(v) for k, v in cross_excluded.items()}), flush=True)

    validation = [dict(r, 噪声=sigma) for sigma in (15, 25, 50) for r in wed_hold[:4]] + rain_hold[:4]
    validation += haze_validation(haze, report)
    splits = {'训练': [v for g in train.values() for v in g], '验证': validation, '测试': test}
    hashes = {k: {image_info(r['清晰图'])['像素哈希'] for r in rows} for k, rows in splits.items()}
    overlap = {f'{a}与{b}': sorted(hashes[a] & hashes[b]) for a, b in [('训练', '验证'), ('训练', '测试'), ('验证', '测试')]}
    if any(overlap.values()):
        report['状态'] = '失败：像素哈希重叠'
        report['跨集合像素哈希重叠'] = overlap
        dump(REPORT, report)
        raise RuntimeError('训练/验证/测试GT像素重复：停止创建正式清单')
    limits = [
        '使用作者公开的6000对ITS/OTS混合训练子集；按作者论文说明各3000。全部进入训练清单，实际训练覆盖量仍须训练日志证明。',
        '未逐张恢复OTS/ITS原始身份；若课程只允许OTS，仍需另做室外划分。',
        '固定验证用于本机小预算监控；去噪仅4个场景×3噪声、去雨4对、去雾最多4对，不能单独证明收敛或完整基准性能。',
        '已做清晰图像素哈希跨集合检查，去雾镜像另做64位DCT感知哈希及32×32 RGB缩略图相似筛查；未证明所有可能裁剪/近邻帧的场景级独立性。',
        '正式测试沿用既有RGB图像及本机协议；与论文数据版本、裁边和指标实现的最终对齐另行记录。']
    metadata = {'范围': '完整已下载三任务数据，独立训练监控验证；不宣称充分训练已完成',
                '训练': train, '验证': validation, '测试': test,
                '独立留出全部': {'WED': wed_hold, 'RainTrainL': rain_hold},
                '因验证相同像素额外排除': dn_duplicate_excluded,
                '因跨任务验证测试GT相同像素排除': cross_excluded,
                '来源': {'去噪': 'PromptIR官方数据链接，BSD400+WED；CBSD68来自IRCNN作者库',
                         '去雨': 'Rain100L作者数据，训练200对/测试100对',
                         '去雾训练': 'HUSTSYJ/DA_dahazing作者数据包：ITS3000+OTS3000，保留全部6000对',
                         '去雾验证': SOURCE + ' 非官方ITS镜像，按文件ID前缀配对，仅训练监控',
                         '去雾测试': 'RESIDE官方SOTS户外500对'},
                '限制': limits, '跨集合像素哈希检查': 'PASS',
                '去噪训练噪声': [15, 25, 50], '去噪噪声策略': '由训练器每步从15/25/50均匀采样；验证/测试噪声固定且种子独立'}
    dump(MANIFEST, metadata)
    report.update({'状态': '通过', '训练数量': {k: len(v) for k, v in train.items()},
                   '验证数量': dict(Counter(r['任务'] for r in validation)),
                   '测试数量': dict(Counter(r['任务'] for r in test)),
                   '留出WED数量': len(wed_hold), '留出Rain数量': len(rain_hold),
                   'Rain训练清晰场景数': len(rain_groups) - len(rain_hold_hashes),
                   '检查全部唯一文件数量': len(CACHE), '最小图像宽高': min(min(v['尺寸']) for v in CACHE.values()),
                   '跨集合像素哈希重叠': {k: len(v) for k, v in overlap.items()},
                   '清单SHA256': sha256(MANIFEST), '耗时秒': round(time.time() - started, 2), '限制': limits})
    report['图像检查证据'] = {p: {k: v for k, v in obj.items() if k not in {'缩略图', '感知哈希'}} for p, obj in CACHE.items()}
    dump(REPORT, report)
    lines = ['# 正式三任务数据清单检查', '', '检查时间：' + report['日期'], '',
             '结果：通过。每张图片实际打开、转RGB并读取像素；每对退化/清晰图片尺寸一致，全部满足128×128裁剪条件。', '',
             '| 集合 | 去噪 | 去雨 | 去雾 |', '|---|---:|---:|---:|']
    for name, counts in [('训练', report['训练数量']), ('训练监控验证', report['验证数量']), ('最终测试', report['测试数量'])]:
        lines.append(f"| {name} | {counts.get('去噪', 0)} | {counts.get('去雨', 0)} | {counts.get('去雾', 0)} |")
    lines += ['', f'WED留出{len(wed_hold)}张，RainTrainL按GT像素场景分组留出{len(rain_hold)}对，全部从训练剔除；验证只取其中4个去噪场景和4个去雨场景。',
              f'此外从去噪训练额外排除{len(dn_duplicate_excluded)}张与WED验证留出图像素完全相同的副本；排除文件记录在清单中。',
              f'跨任务重复检查还从去噪训练排除{len(cross_excluded["去噪"])}张、去雨训练排除{len(cross_excluded["去雨"])}对与最终测试或全部验证留出GT像素相同的图；原始数据保留，只修改正式训练清单。',
              '正式去噪训练来源数量：' + str(dict(Counter(r['来源'] for r in train['去噪']))) + '；跨任务排除来源数量：' + str(report['跨任务排除各来源数量']) + '。原始BSD400全部400张仍保存在数据目录。',
              '去噪验证/最终测试包含σ=15、25、50，表内去噪计数按噪声设置展开；训练表按清晰图数量计数。',
              '验证集参与训练监控与选择权重；CBSD68、Rain100L测试、SOTS户外全部只供最终评价。', '',
              '去雾训练全部保留6000对，来源与作者ITS/OTS各3000说明见[去雾数据来源确认](./去雾数据来源确认.md)。',
              f'新增去雾验证：{len([r for r in validation if r["任务"] == "去雾"])}对，来自[ITS非官方公开镜像]({SOURCE})。',
              '镜像文档声明其val为ITS的一部分，非SOTS户外测试；候选清晰图与6000训练GT进行像素哈希、DCT感知哈希和32×32 RGB缩略图比较。高度相似者过滤，不以文件编码不同当作独立证据。',
              '感知哈希汉明距离≤6或缩略图MAE≤12（像素范围0–255）则剔除。筛查仅排除检测到的重复，不证明所有语义场景独立。', '',
              f'全部唯一文件实际检查：{len(CACHE)}；检查耗时：{report["耗时秒"]}秒。跨训练/验证/测试清晰图像素哈希重复均为0。',
              '完整文件SHA256、像素哈希、尺寸、具体留出名单、镜像下载来源和候选相似度保存在同名JSON和数据清单JSON中。', '',
              '**该报告只证明数据准备完成，不代表模型已经充分训练，更不代表正式PSNR/SSIM已经产生。**', '', '仍需保留的限制：', '']
    lines += ['- ' + v for v in limits]
    REPORT.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('状态', '训练数量', '验证数量', '测试数量', '耗时秒')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
