"""CDD-11独立实验路径和可追溯保存工具，不修改已有ABC实验。"""
from pathlib import Path
import csv, hashlib, json, os, time
from 安全续训入口 import atomic_json

ROOT = Path(__file__).absolute().parent.parent
BASE = Path('E:/图像复原实验资源/CDD十一类基础实验')
DATA = BASE / '官方数据'
CONTROL = BASE / '控制与进度'
OUT = BASE / '完整测试与汇报'
CFG = ROOT / '05_实验结果/配置/CDD十一类_原始模型基础训练.json'
MANIFEST = BASE / '数据清单与核验/正式数据清单.json'
EXP = 'CDD十一类_原始全部提示_从零基础训练'
TRAIN_OUT = ROOT / '05_实验结果/记录' / EXP
WEIGHTS = Path('E:/图像复原实验资源/模型权重/正式分段训练') / EXP
REV = '52a185b4266f6b1093b6391294ce2c230cc35c6c'
URL = 'https://huggingface.co/datasets/gy65896/CDD-11'
PROCESS_START = time.time()
COMBOS = ['low','haze','rain','snow','low_haze','low_rain','low_snow','haze_rain','haze_snow','low_haze_rain','low_haze_snow']
CN = dict(zip(['clear']+COMBOS, ['清晰图','低光','雾','雨','雪','低光加雾','低光加雨','低光加雪','雾加雨','雾加雪','低光加雾加雨','低光加雾加雪']))

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(path, rows):
    import io
    s=io.StringIO(newline=''); w=csv.DictWriter(s,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic_bytes(path,('\ufeff'+s.getvalue()).encode('utf-8'))

def atomic_bytes(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.临时'); temp.write_bytes(data)
    from 安全续训入口 import replace_with_retry
    replace_with_retry(temp,path)

def paused(): return (CONTROL/'请求暂停.txt').exists()

def status(stage, **values):
    CONTROL.mkdir(parents=True,exist_ok=True)
    atomic_json(CONTROL/'阶段进度.json',{'阶段':stage,'进程PID':os.getpid(),'开始Unix时间':PROCESS_START,'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),**values})

class PauseRequested(Exception): pass

def check_pause():
    if paused(): raise PauseRequested('用户请求保存并暂停')
