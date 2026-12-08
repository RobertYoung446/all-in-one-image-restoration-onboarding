"""供两个中文窗口共用的CDD控制桥；评价按已提交图像续测。"""
from CDD11实验公共 import ROOT,BASE,CONTROL,OUT,EXP,atomic_json,atomic_bytes
from 中文训练控制台 import shared_json,recorded_process_alive
from pathlib import Path
import os,subprocess,time
BATCH=CONTROL/'批次状态.json'
FLAG=CONTROL/'请求暂停.txt'
MANUAL=CONTROL/'训练控制/手动控制状态.json'

def safe(path):
    try: return shared_json(path) or {}
    except (OSError,ValueError): return {}

def snapshot():
    batch=safe(BATCH); stage=safe(CONTROL/'阶段进度.json'); manual=safe(MANUAL)
    child={'进程PID':batch.get('子进程PID'),'开始Unix时间':batch.get('子进程开始Unix时间')}
    active=recorded_process_alive(batch) or recorded_process_alive(child) or recorded_process_alive(manual) or recorded_process_alive(stage)
    done=safe(OUT/'全部完成.json').get('状态')=='全部完成'
    pending=active and FLAG.exists()
    label='全部完成' if done else ('正在保存并暂停' if pending else '运行中' if active else '已暂停' if FLAG.exists() or batch.get('状态')=='已暂停' else batch.get('状态','尚未启动'))
    # 恢复时会重放已有CSV和SHA检查，已提交图像数才是持久进度，避免显示倒退。
    committed=sum(1 for _ in (OUT/'逐图结果').glob('*/*/完成记录.json'))
    return {'活动':bool(active),'完成':done,'等待暂停':bool(pending),'状态':label,'已保存图像':committed,'目标':2200,'阶段':stage.get('阶段',batch.get('阶段','待启动')),'批次':batch,'阶段记录':stage}

def request_pause():
    CONTROL.mkdir(parents=True,exist_ok=True)
    before=snapshot()
    atomic_bytes(FLAG,'用户请求暂停CDD；在安全边界保留结果后退出'.encode('utf-8'))
    manual=safe(MANUAL)
    if recorded_process_alive(manual):
        atomic_json(CONTROL/'训练控制/暂停请求.json',{'进程PID':manual['进程PID'],'控制令牌':manual['控制令牌'],'实验编号':EXP})
    atomic_json(CONTROL/'评价暂停请求.json',{'请求时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),'请求Unix时间':time.time(),'请求前已保存图像':before['已保存图像'],'目标批次PID':before['批次'].get('进程PID'),'目标评价PID':before['批次'].get('子进程PID'),'说明':'使用CDD目录的暂停标志；保留当前图像完整提交，随后释放进程和内存'})
    return snapshot()

def resume():
    state=snapshot()
    if state['完成']: return None
    if state['活动']: raise RuntimeError('CDD仍在保存或运行，等待安全退出后再继续')
    python=Path('E:/Anaconda3/envs/promptir310/pythonw.exe')
    if not python.exists(): raise FileNotFoundError('找不到实际Anaconda解释器：'+str(python))
    CONTROL.mkdir(parents=True,exist_ok=True)
    with (CONTROL/'启动日志.log').open('a',encoding='utf-8') as log:
        child=subprocess.Popen([str(python),'-X','utf8','-u',str(ROOT/'运行脚本/执行CDD十一类基础实验.py'),'--继续'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    return child.pid
