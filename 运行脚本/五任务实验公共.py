"""五任务独立目录、原子保存和暂停控制；不改变ABC/CDD源码与结果。"""
from pathlib import Path
import csv, hashlib, io, json, os, time
from 安全续训入口 import atomic_json, replace_with_retry
ROOT=Path(__file__).absolute().parent.parent
BASE=Path('F:/图像复原实验资源/五任务基础实验')
DATA=BASE/'完整数据'
CONTROL=BASE/'控制与进度'
OUT=BASE/'完整测试与汇报'
MANIFEST=BASE/'数据清单与核验/正式数据清单.json'
CFG=ROOT/'05_实验结果/配置/五任务_原始全部提示_从零基础训练.json'
EXP='五任务_原始全部提示_从零基础训练'
TRAIN_OUT=ROOT/'05_实验结果/记录'/EXP
WEIGHTS=Path('E:/图像复原实验资源/模型权重/正式分段训练')/EXP
CDD=Path('E:/图像复原实验资源/CDD十一类基础实验')
BASELINE=Path('E:/图像复原实验资源/论文指标复现/2026年10月12日_官方协议完整评价')
TASKS=['去噪','去雨','去雾','去模糊','低光增强']
PROCESS_START=time.time()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def atomic_bytes(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.临时')
    with temp.open('wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
    replace_with_retry(temp,path)
def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write_csv(path,rows):
    if not rows: raise ValueError('禁止空指标')
    s=io.StringIO(newline=''); w=csv.DictWriter(s,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    atomic_bytes(path,('\ufeff'+s.getvalue()).encode('utf-8'))
def paused(): return (CONTROL/'请求暂停.txt').exists()
class PauseRequested(Exception): pass
def check_pause():
    if paused(): raise PauseRequested('用户请求保存暂停')
def status(stage,**values):
    atomic_json(CONTROL/'阶段进度.json',{'阶段':stage,'进程PID':os.getpid(),'开始Unix时间':PROCESS_START,'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),**values})
