"""整理真实数据，并按官方 CDD-11 压缩包选取明确标注的小样本。"""
from pathlib import Path
import argparse
import json
import zipfile
from remotezip import RemoteZip

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = Path('E:/图像复原实验资源')
DATA = RESOURCES / '实验数据'
COMBOS = ['low', 'haze', 'rain', 'snow', 'low_haze', 'low_rain', 'low_snow',
          'haze_rain', 'haze_snow', 'low_haze_rain', 'low_haze_snow']
CN = {'clear': '清晰图', 'low': '低光', 'haze': '雾', 'rain': '雨', 'snow': '雪',
      'low_haze': '低光加雾', 'low_rain': '低光加雨', 'low_snow': '低光加雪',
      'haze_rain': '雾加雨', 'haze_snow': '雾加雪',
      'low_haze_rain': '低光加雾加雨', 'low_haze_snow': '低光加雾加雪'}


def extract_local():
    mapping = [('BSD400.zip', '去噪/训练/BSD400'), ('WED.zip', '去噪/训练/WED'),
               ('SOTS.zip', '去雾/测试'), ('LOL.zip', '低光'),
               ('去雨数据/Rain100L.zip', '去雨/测试'),
               ('去雨数据/RainTrainL.zip', '去雨/训练')]
    for archive, target in mapping:
        src, dst = DATA / archive, DATA / target
        if not src.exists() or not zipfile.is_zipfile(src):
            print('待准备:', src, flush=True)
            continue
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                if info.is_dir() or '__MACOSX' in info.filename:
                    continue
                parts = Path(info.filename).parts
                if '..' in parts or Path(info.filename).is_absolute():
                    raise ValueError('压缩包路径越界')
                if Path(info.filename).suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp'}:
                    continue
                # 只保留辨认配对所需层级，所有本项目创建的目录采用中文。
                if archive == 'SOTS.zip':
                    if '/outdoor/' not in info.filename.lower():
                        continue
                    group = '清晰图' if '/gt/' in info.filename.lower() else '退化图'
                    out = dst / group / Path(info.filename).name
                elif archive == 'LOL.zip':
                    lower = info.filename.lower()
                    split = '训练' if 'our485' in lower else '测试' if 'eval15' in lower else None
                    if split is None:
                        continue
                    group = '清晰图' if '/high/' in lower else '退化图'
                    out = dst / split / group / Path(info.filename).name
                elif archive in ['BSD400.zip', 'WED.zip']:
                    out = dst / Path(info.filename).name
                else:
                    lower = info.filename.lower()
                    group = '雨区域掩膜' if Path(lower).name.startswith('rainregion') else '雨纹分量' if Path(lower).name.startswith('rainstreak') else '清晰图' if ('norain' in lower or '/gt/' in lower or '/target/' in lower) else '退化图'
                    out = dst / group / Path(info.filename).name
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    out.write_bytes(z.read(info))
        print('已整理:', dst, flush=True)


def cdd_subset(split, count):
    label = '训练' if split == 'train' else '测试'
    dst = DATA / 'CDD-11小样本' / label
    url = f'https://huggingface.co/datasets/gy65896/CDD-11/resolve/main/{split}.zip?download=true'
    with RemoteZip(url, timeout=60) as z:
        names = z.namelist()
        clear = sorted(n for n in names if '/clear/' in n and n.lower().endswith('.png'))[:count]
        if len(clear) != count:
            raise ValueError('清晰图数量不足')
        index = set(names)
        for entry in clear:
            for group in ['clear'] + COMBOS:
                remote = entry.replace('/clear/', f'/{group}/')
                if remote not in index:
                    raise ValueError(f'缺少配对: {remote}')
                out = dst / CN[group] / Path(remote).name
                out.parent.mkdir(parents=True, exist_ok=True)
                if not out.exists():
                    out.write_bytes(z.read(remote))
                print('CDD-11 已保存:', label, CN[group], out.name, flush=True)
    meta = {'来源': url, '原始划分': split, '每类清晰场景数量': count,
            '原始组合': COMBOS, '本地目录映射': CN,
            '范围': '官方数据的小样本流程验证，不是完整 CDD-11 基准评价'}
    (dst / '来源说明.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cdd', action='store_true')
    args = p.parse_args()
    extract_local()
    if args.cdd:
        cdd_subset('train', 2)
        cdd_subset('test', 1)
