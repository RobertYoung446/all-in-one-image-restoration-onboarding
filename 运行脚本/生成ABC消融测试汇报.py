"""核验已完成的整图测试并生成报告；只读原始图像/权重，报告写入各自结果目录。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import zipfile

_DLL_HANDLES = []
_LIBRARY_BIN = Path(sys.prefix) / 'Library/bin'
if os.name == 'nt' and _LIBRARY_BIN.is_dir():
    os.environ['PATH'] = str(_LIBRARY_BIN) + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        _DLL_HANDLES.append(os.add_dll_directory(str(_LIBRARY_BIN)))

from 中文训练控制台 import atomic_json

ROOT = Path(__file__).absolute().parent.parent
BASE = Path('E:/图像复原实验资源/本机两万步模型测试')
OFFICIAL = Path('E:/图像复原实验资源/论文指标复现/2026年10月12日_官方协议完整评价')
PATHS = {'A': BASE / '2026年10月12日_A组20000步_完整评价',
         **{g: BASE / f'2026年10月18日_{g}组20000步_完整评价' for g in ('B', 'C')}}
PROMPTS = {'A': [1, 2, 3], 'B': [3], 'C': [1]}
GROUPS = [('去噪_σ15', 68), ('去噪_σ25', 68), ('去噪_σ50', 68), ('去雨_Rain100L', 100), ('去雾_SOTS户外', 500)]
AUDIT = ROOT / '05_实验结果/记录/2026年10月18日_ABC完成核查/ABC训练完成核验.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.临时')
    temporary.write_bytes(value.encode('utf-8'))
    delays = (.05, .1, .2, .4, .8, 1., 1., 1.)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(temporary, path)
            break
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def write_csv(path, rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    text(path, '\ufeff' + buffer.getvalue())


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def html_report(path, title, paragraphs, headers, rows, images=()):
    result = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>' + html.escape(title) + '</title>',
              '<style>body{font:17px/1.7 "Microsoft YaHei",sans-serif;max-width:1200px;margin:36px auto;padding:0 24px;color:#203047}table{border-collapse:collapse;width:100%;font-size:15px}td,th{border:1px solid #ccd5df;padding:9px;text-align:left}th{background:#e9f0f7}img{max-width:100%;margin:20px 0}p{margin:18px 0}</style>',
              '<h1>' + html.escape(title) + '</h1>']
    result += ['<p>' + html.escape(p) + '</p>' for p in paragraphs]
    result.append('<table><tr>' + ''.join('<th>' + html.escape(h) + '</th>' for h in headers) + '</tr>')
    result += ['<tr>' + ''.join('<td>' + html.escape(str(c)) + '</td>' for c in row) + '</tr>' for row in rows]
    result.append('</table>')
    for image in images:
        result.append('<img src="' + html.escape(image, quote=True) + '">')
    result.append('<p>完整逐图图像、float32数组和SHA记录继续保留在原中文结果目录。汇报ZIP不包含全部原始数组。</p></html>')
    text(path, '\n'.join(result))


def validate(group, rehash=True):
    root = PATHS[group]
    completed, identity, source = (read_json(root / p) for p in ('完成核验.json', '实验身份.json', '模型来源.json'))
    ensure(completed.get('状态') == '完整评价已完成' and completed.get('样本数') == completed.get('目标') == 804,
           f'{group}组尚未完成804项')
    ensure(completed['实验身份SHA256'] == identity['实验身份SHA256'], f'{group}组完成身份不符')
    ensure(source['global_step'] == source['累计训练步数'] == 20000 and source['配置']['启用提示层'] == PROMPTS[group],
           f'{group}组模型步数/提示设置不符')
    weight_hash = read_json(AUDIT)['三组'][group]['最新断点']['SHA256']
    ensure(source['权重']['SHA256'] == identity['权重']['SHA256'] == weight_hash, f'{group}组模型来源不符')
    ensure(sha(Path(source['权重']['路径'])) == weight_hash, f'{group}组原权重发生改变')
    manifest = read_json(root / '冻结测试清单.json')
    baseline_identity = read_json(OFFICIAL / '实验身份.json')
    ensure(sha(root / '冻结测试清单.json') == identity['测试清单SHA256'] == baseline_identity['测试清单SHA256'],
           f'{group}组冻结清单未与官方/A对齐')
    rows = read_csv(root / '逐图指标.csv')
    ensure(len(rows) == 804 and [int(r['全局序号']) for r in rows] == list(range(1, 805)), f'{group}组指标缺号/重复')
    ensure(Counter(r['组别'] for r in rows) == dict(GROUPS), f'{group}组分组计数异常')
    ensure(len({r['样本标识'] for r in rows}) == 804, f'{group}组样本重复')
    file_index = []
    for row, sample in zip(rows, manifest['样本']):
        ensure(row['样本标识'] == sample['样本标识'], f'{group}组样本顺序改变')
        record_path = root / '逐图结果' / sample['组别'] / sample['样本标识'] / '完成记录.json'
        record = read_json(record_path)
        baseline = read_json(OFFICIAL / '逐图结果' / sample['组别'] / sample['样本标识'] / '完成记录.json')
        ensure(record['实验身份SHA256'] == identity['实验身份SHA256'] and record['样本'] == sample, f'{record_path}: 身份不符')
        for field in ('组别', '样本标识', '全局序号', '组内序号', '评价宽', '评价高'):
            ensure(str(row[field]) == str(record['指标'][field]), f'{record_path}: CSV样本元数据不符')
        for metric in ('输入PSNR', '输入SSIM', '复原PSNR', '复原SSIM'):
            value = float(row[metric])
            ensure(math.isfinite(value) and math.isclose(value, record['指标'][metric], rel_tol=1e-12, abs_tol=1e-10),
                   f'{record_path}: CSV与完成记录指标不符')
        for metric in ('输入PSNR', '输入SSIM'):
            ensure(math.isclose(float(row[metric]), baseline['指标'][metric], rel_tol=1e-12, abs_tol=1e-10), f'{record_path}: 输入指标不一致')
        names = {Path(rel).name for rel in record['保存文件']}
        ensure({'退化输入.png', '清晰目标.png', '模型复原.png', '复原_float32.npy'}.issubset(names), f'{record_path}: 产物缺失')
        for rel, proof in record['保存文件'].items():
            artifact = root / rel
            ensure(artifact.resolve().is_relative_to(root.resolve()), f'{artifact}: 路径越界')
            ensure(artifact.is_file() and artifact.stat().st_size == proof['字节'], f'{artifact}: 文件缺失/大小不符')
            if rehash:
                ensure(sha(artifact) == proof['SHA256'], f'{artifact}: SHA不符')
            if artifact.name in ('退化输入.png', '清晰目标.png'):
                ensure(proof == baseline['保存文件'][rel], f'{artifact}: 输入/GT未与官方和A一致')
            file_index.append({'相对路径': rel, '字节': proof['字节'], 'SHA256': proof['SHA256']})
    aggregates = []
    saved_aggregates = {r['组别']: r for r in read_csv(root / '汇总指标.csv')}
    for name, count in GROUPS:
        subset = [r for r in rows if r['组别'] == name]
        values = {k: statistics.fmean(float(row[k]) for row in subset) for k in ('复原PSNR', '复原SSIM', '输入PSNR', '输入SSIM')}
        ensure(len(subset) == count and int(saved_aggregates[name]['已完成']) == count, f'{group}/{name}: 数量不符')
        ensure(math.isclose(values['复原PSNR'], float(saved_aggregates[name]['PSNR']), abs_tol=1e-9)
               and math.isclose(values['复原SSIM'], float(saved_aggregates[name]['SSIM']), abs_tol=1e-10), f'{group}/{name}: 均值不符')
        aggregates.append({'模型组': group, '评价组': name, '样本数': count, 'PSNR': values['复原PSNR'], 'SSIM': values['复原SSIM'],
                           '输入PSNR': values['输入PSNR'], '输入SSIM': values['输入SSIM']})
    if group != 'A':
        prompt = read_json(root / '提示层核验.json')
        ensure(prompt['状态'] == 'PASS' and prompt['组别'] == group and prompt['启用提示层'] == PROMPTS[group]
               and prompt['模型权重SHA256'] == weight_hash, f'{group}组提示输出未核验')
        for level in (1, 2, 3):
            info = prompt['实际提示输出'][str(level)]
            ensure(info['全部为有限数'] and ((info['非零元素'] > 0) == (level in PROMPTS[group])), f'{group}组prompt{level}输出不符')
        aligned = read_json(root / '输入对齐核验.json')
        ensure(aligned['全部输入GT均对齐'] and aligned['本次运行对齐样本数'] == 804, f'{group}组未完整核验输入')
        for name, digest in identity['源码SHA256'].items():
            ensure(sha(root / '源码快照' / name) == digest, f'{group}组源码快照改变：{name}')
        if rehash:
            write_csv(root / '文件校验索引.csv', file_index)
            atomic_json(root / '完整测试核验.json', {'状态': 'PASS', '时间': time.strftime('%Y-%m-%d %H:%M:%S %z'),
                        '完成数': 804, '逐图顺序唯一': True, '输入GT与官方及A同源': True,
                        '原权重与两万步完成核验SHA一致': True, '提示输出开关实际核验通过': True,
                        '保存文件数': len(file_index), '全部保存文件SHA已重算': True,
                        '逐图均值与汇总一致': True, '实验身份SHA256': identity['实验身份SHA256'], '问题': []})
    return aggregates


def report_group(group):
    stats = validate(group, rehash=True)
    a = {r['评价组']: r for r in validate('A', rehash=False)}
    official = {r['组别']: r for r in read_csv(OFFICIAL / '汇总指标.csv')}
    rows, comparisons = [], []
    for row in stats:
        name = row['评价组']
        delta = row['PSNR'] - a[name]['PSNR']
        rows.append([name, row['样本数'], f"{row['PSNR']:.4f}", f"{row['SSIM']:.6f}",
                     f"{a[name]['PSNR']:.4f}", f'{delta:+.4f}', f"{float(official[name]['PSNR']):.4f}"])
        comparisons.append({**row, 'A组PSNR': a[name]['PSNR'], 'A组SSIM': a[name]['SSIM'],
                            '相对A_PSNR差': delta, '相对A_SSIM差': row['SSIM'] - a[name]['SSIM'],
                            '官方预训练PSNR': float(official[name]['PSNR']), '官方预训练SSIM': float(official[name]['SSIM'])})
    root = PATHS[group]
    title = f'{group}组最终20000步模型：804次完整测试'
    paragraphs = ['已完成804/804，全部保存文件SHA、提示开关、同样本输入和指标汇总均核验通过。',
                  f'启用提示层：{PROMPTS[group]}。未启用的提示生成输出置零，交互和降维层保留。',
                  '与A组固定相同20000步预算、测试清单、去噪随机流和指标协议；官方预训练权重单独作为参考。',
                  '有限CPU预算、单随机种子结果，不代表充分收敛或论文原训练预算复现。']
    headers = ['评价组', '数量', f'{group} PSNR', f'{group} SSIM', 'A PSNR', '相对A PSNR差', '官方预训练PSNR']
    write_csv(root / '与A及官方预训练对照.csv', comparisons)
    text(root / '汇报说明.md', '# ' + title + '\n\n' + '\n\n'.join(paragraphs) + '\n\n' + table(headers, rows) + '\n')
    html_report(root / '汇报说明.html', title, paragraphs, headers, rows)
    with zipfile.ZipFile(root / '汇报材料.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('汇报说明.md', '汇报说明.html', '与A及官方预训练对照.csv', '逐图指标.csv', '汇总指标.csv',
                     '模型来源.json', '实验身份.json', '完成核验.json', '完整测试核验.json', '提示层核验.json',
                     '输入对齐核验.json', '文件校验索引.csv', '协议自检.json', '运行环境与协议.json', '运行输出.log'):
            archive.write(root / name, name)
        for path in (root / '汇报对比图').rglob('*.png'):
            archive.write(path, path.relative_to(root).as_posix())
        for path in (root / '源码快照').rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(root / '汇报材料.zip') as archive:
        ensure(archive.testzip() is None, f'{group}汇报ZIP校验失败')
    print(f'{group}组804/804完整核验与汇报PASS：{root}', flush=True)


def report_all():
    for group in ('B', 'C'):
        check = read_json(PATHS[group] / '完整测试核验.json')
        ensure(check['状态'] == 'PASS' and check['全部保存文件SHA已重算']
               and check['实验身份SHA256'] == read_json(PATHS[group] / '实验身份.json')['实验身份SHA256'],
               f'{group}组尚未通过全部文件SHA核验')
    by_group = {group: validate(group, rehash=False) for group in ('A', 'B', 'C')}
    output = BASE / '2026年10月18日_ABC提示层消融汇报'
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, count in GROUPS:
        cells = [name, count]
        for group in ('A', 'B', 'C'):
            row = next(r for r in by_group[group] if r['评价组'] == name)
            cells += [f"{row['PSNR']:.4f}", f"{row['SSIM']:.6f}"]
        rows.append(cells)
    headers = ['评价组', '数量', 'A PSNR', 'A SSIM', 'B PSNR', 'B SSIM', 'C PSNR', 'C SSIM']
    write_csv(output / 'ABC完整测试指标.csv', [row for group in by_group.values() for row in group])
    paragraphs = ['A全部提示、B仅深层、C仅浅层；每组最终20000步，统一804次同协议整图测试。',
                  'B/C共新增1608次正式评价；A原有804次结果直接复用。全部分组样本数、输入/GT、模型来源和指标均已核验。',
                  '消融是关闭部分提示生成输出，完整网络参数结构保留；B对C主要比较位置，A对B/C同时改变数量和位置。',
                  '仅一个随机种子、有限CPU训练预算。结果说明本次设置下的差异，不代表统计显著性或充分收敛性能。']
    for name, _ in GROUPS:
        values = {g: next(r for r in by_group[g] if r['评价组'] == name) for g in ('A', 'B', 'C')}
        comparisons = []
        for group in ('B', 'C'):
            comparisons.append(f"{group}相对A：PSNR {values[group]['PSNR'] - values['A']['PSNR']:+.4f} dB，"
                               f"SSIM {values[group]['SSIM'] - values['A']['SSIM']:+.6f}")
        paragraphs.append(name + '；' + '；'.join(comparisons) + '。')
    paragraphs.append('汇报时按五个评价组分别比较，不将样本数不同的任务混成一个总均分。'
                      '提示输出置零保留完整网络结构，不能据此宣称参数量减少。'
                      '图像部分包含每组预定首样例，以及按ABC三组逐图PSNR均值排序取最低的一个低分样例；'
                      '后者是测试后的描述性观察，用于检查残留退化和细节损失，不替代完整均值或作为新的调参验证集。')
    title = 'PromptIR提示层消融：A/B/C最终20000步完整测试'
    images = []
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        x = list(range(5))
        fig, ax = plt.subplots(figsize=(12, 5))
        for index, (group, color) in enumerate(zip(('A', 'B', 'C'), ('#377eb8', '#e69f00', '#4daf4a'))):
            ax.bar([p + (index - 1) * .24 for p in x], [r['PSNR'] for r in by_group[group]], .24,
                   label={'A': 'A 全部提示', 'B': 'B 仅深层', 'C': 'C 仅浅层'}[group], color=color)
        ax.set_xticks(x, [name for name, _ in GROUPS])
        ax.set_ylabel('PSNR (dB)')
        ax.legend()
        ax.set_title('相同20000步预算、相同完整测试输入')
        fig.tight_layout()
        fig.savefig(output / 'ABC完整测试PSNR对比.png', dpi=160)
        plt.close(fig)
        audit = read_json(AUDIT)
        fig, ax = plt.subplots(figsize=(12, 5))
        for group in ('A', 'B', 'C'):
            curve = audit['三组'][group]['验证曲线']
            ax.plot([r['步数'] for r in curve], [r['按任务平均PSNR'] for r in curve], label=group)
        ax.set_xlabel('训练步数')
        ax.set_ylabel('独立小验证：三任务等权平均PSNR (dB)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / 'ABC独立验证曲线.png', dpi=160)
        plt.close(fig)
        images = ['ABC完整测试PSNR对比.png', 'ABC独立验证曲线.png']
    except ImportError:
        paragraphs.append('绘图库不可用，所有数值表与原始结果均已保存。')
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    manifest = read_json(PATHS['A'] / '冻结测试清单.json')
    indices = {group: {row['样本标识']: row for row in read_csv(path / '逐图指标.csv')}
               for group, path in PATHS.items()}
    selections = []
    for name, _ in GROUPS:
        candidates = [row for row in manifest['样本'] if row['组别'] == name]
        selections.append((name, '代表图', candidates[0]))
        lowest = min(candidates, key=lambda row: statistics.mean(
            float(indices[g][row['样本标识']]['复原PSNR']) for g in ('A', 'B', 'C')))
        selections.append((name, '低分样例', lowest))
    for name, kind, sample in selections:
        identifier = sample['样本标识']
        sample_dirs = {group: path / '逐图结果' / name / identifier for group, path in PATHS.items()}
        panels = [('退化输入', sample_dirs['A'] / '退化输入.png', ''),
                  *[(f'{group}组 ' + {'A': '全部提示', 'B': '仅深层', 'C': '仅浅层'}[group],
                     sample_dirs[group] / '模型复原.png',
                     f"PSNR {float(indices[group][identifier]['复原PSNR']):.2f} / SSIM {float(indices[group][identifier]['复原SSIM']):.4f}")
                    for group in ('A', 'B', 'C')],
                  ('清晰目标', sample_dirs['A'] / '清晰目标.png', '')]
        with Image.open(panels[0][1]) as original:
            height = round(original.height * 240 / original.width)
        canvas = Image.new('RGB', (1200, height + 100), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), name + ' ' + kind + ' ' + identifier + '；展示图缩放，指标按原图计算', font=font, fill='#203047')
        for index, (label, path, metric) in enumerate(panels):
            with Image.open(path) as image:
                canvas.paste(image.convert('RGB').resize((240, height), Image.Resampling.LANCZOS), (index * 240, 100))
            draw.text((index * 240 + 5, 38), label, font=font, fill='#203047')
            draw.text((index * 240 + 5, 68), metric, font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 12), fill='#203047')
        filename = kind + '_' + name + '.png'
        canvas.save(output / filename)
        images.append(filename)
    text(output / '汇报说明.md', '# ' + title + '\n\n' + '\n\n'.join(paragraphs) + '\n\n' + table(headers, rows) + '\n')
    html_report(output / '汇报说明.html', title, paragraphs, headers, rows, images)
    atomic_json(output / '完成核验.json', {'状态': 'PASS', '时间': time.strftime('%Y-%m-%d %H:%M:%S %z'),
                'A完成数': 804, 'B完成数': 804, 'C完成数': 804, '新增B_C测试数': 1608,
                '同预算': 20000, '同冻结清单及输入GT': True, '结果目录': {k: str(v) for k, v in PATHS.items()}})
    with zipfile.ZipFile(output / 'ABC消融汇报材料.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output.iterdir():
            if path.is_file() and path.suffix != '.zip':
                archive.write(path, path.name)
        for group in ('B', 'C'):
            for name in ('完整测试核验.json', '提示层核验.json', '模型来源.json', '实验身份.json', '逐图指标.csv',
                         '汇总指标.csv', '与A及官方预训练对照.csv', '输入对齐核验.json'):
                archive.write(PATHS[group] / name, group + '/' + name)
        archive.write(AUDIT, '训练完成核验.json')
    with zipfile.ZipFile(output / 'ABC消融汇报材料.zip') as archive:
        ensure(archive.testzip() is None, 'ABC汇报ZIP校验失败')
    print('ABC消融正式测试与汇总报告已完成：' + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--组别', choices=('A', 'B', 'C', '全部'), required=True)
    args = parser.parse_args()
    if args.组别 == '全部':
        report_all()
    elif args.组别 == 'A':
        result = validate('A', rehash=False)
        print(json.dumps({'状态': 'PASS', '只读A结果验证': result}, ensure_ascii=False), flush=True)
    else:
        report_group(args.组别)


if __name__ == '__main__':
    main()
