"""可恢复的CDD11数据→独立启动核验→训练→完整测试与汇报流水线。"""
from CDD11实验公共 import *
import argparse, ctypes, subprocess, sys, traceback, uuid
from 中文训练控制台 import recorded_process_alive, shared_json

BATCH=CONTROL/'批次状态.json'
LOCK=CONTROL/'批次运行锁.json'
MANUAL=CONTROL/'训练控制'

def child_active(s):
    return recorded_process_alive({'进程PID':s.get('子进程PID'),'开始Unix时间':s.get('子进程开始Unix时间')})

def main(resume=False):
    CONTROL.mkdir(parents=True,exist_ok=True)
    # 已在前台开始的独立下载可以被接管监看，不会启动第二个下载写入者。
    old=shared_json(BATCH) or {}
    if recorded_process_alive(old) or child_active(old) or recorded_process_alive(shared_json(MANUAL/'手动控制状态.json')):
        raise RuntimeError('CDD实验已有活动进程，拒绝重复启动')
    token=uuid.uuid4().hex; stamp=time.time()
    state={'状态':'运行中','阶段':'启动','进程PID':os.getpid(),'开始Unix时间':stamp,'控制令牌':token,'解释器':sys.executable}
    for _ in range(2):
        try: fd=os.open(str(LOCK),os.O_CREAT|os.O_EXCL|os.O_WRONLY); break
        except FileExistsError:
            prior=shared_json(LOCK)
            if recorded_process_alive(prior): raise RuntimeError('另一CDD批次持有运行锁')
            LOCK.unlink()
    else: raise RuntimeError('不能取得独占运行锁')
    with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump(state,f,ensure_ascii=False)
    if resume: (CONTROL/'请求暂停.txt').unlink(missing_ok=True)
    def publish(stage, **extra):
        state.update({'阶段':stage,'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),**extra}); atomic_json(BATCH,state)
    def forward_pause():
        s=shared_json(MANUAL/'手动控制状态.json')
        if s and recorded_process_alive(s):
            atomic_json(MANUAL/'暂停请求.json',{'进程PID':s['进程PID'],'控制令牌':s['控制令牌'],'实验编号':EXP})
    def run(script, args=()):
        check_pause(); publish(script,子进程PID=None)
        cmd=[sys.executable,'-X','utf8','-u',str(ROOT/'运行脚本'/script),*map(str,args)]
        with (CONTROL/'批次运行输出.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            publish(script,子进程PID=process.pid,子进程开始Unix时间=time.time(),实际命令=cmd)
            while process.poll() is None:
                if paused(): forward_pause()
                time.sleep(1)
            publish(script,子进程PID=None,最近退出码=process.returncode)
            if paused(): raise PauseRequested('用户请求暂停，当前阶段已退出')
            if process.returncode: raise RuntimeError(f'{script}退出码{process.returncode}，见批次运行输出.log')
    guard=ctypes.WinDLL('kernel32').SetThreadExecutionState if os.name=='nt' else None
    if guard: guard(0x80000001)
    try:
        publish('准备官方完整数据')
        external=shared_json(CONTROL/'阶段进度.json')
        external_identity={'进程PID':external.get('进程PID') if external else None,
                           '开始Unix时间':external.get('开始Unix时间',(CONTROL/'阶段进度.json').stat().st_mtime) if external else None}
        if external and external.get('进程PID')!=os.getpid() and recorded_process_alive(external_identity):
            publish('接管现有官方数据下载',子进程PID=external['进程PID'],子进程开始Unix时间=time.time())
            while recorded_process_alive(external_identity): time.sleep(2)
            publish('现有数据准备已退出',子进程PID=None)
            check_pause()
        if not (MANIFEST.parent/'数据完整性核验.json').exists(): run('准备CDD十一类正式数据.py')
        if not (BASE/'启动测速与恢复自检/测速与恢复核验.json').exists(): run('CDD十一类启动测速.py')
        def training(extra=()):
            run('手动训练入口.py',['--配置',CFG,'--控制令牌',uuid.uuid4().hex,'--控制目录',MANUAL,
                '--实验段名','CDD十一类基础实验_'+time.strftime('%Y%m%d_%H%M%S'),*extra])
        if not (WEIGHTS/'最新断点.pth').exists(): training(['--本段步数','11'])
        smoke=BASE/'整图启动检查/完整评价核验.json'
        if not smoke.exists(): run('评价CDD十一类正式模型.py',['--启动检查'])
        train_state=shared_json(TRAIN_OUT/'运行状态.json') or {}
        if train_state.get('实际训练步数')!=read(CFG)['总训练步数'] or train_state.get('状态')!='预算训练结束':
            training()
        check_pause()
        train_state=read(TRAIN_OUT/'运行状态.json')
        if train_state.get('实际训练步数')!=read(CFG)['总训练步数']: raise RuntimeError('训练未完成预算，停止队列')
        if not (OUT/'全部完成.json').exists(): run('CDD完整评价可暂停入口.py')
        proof=read(OUT/'全部完成.json')
        if proof.get('状态')!='全部完成' or proof.get('完整测试对数')!=2200: raise RuntimeError('没有正式完成记录')
        publish('训练、完整测试与汇报均完成',状态='全部完成',子进程PID=None,结果目录=str(OUT))
        print('CDD十一类基础实验全部完成',flush=True)
    except PauseRequested:
        publish('已保存，可继续',状态='已暂停',子进程PID=None)
    except BaseException as e:
        publish('需要检查错误后继续',状态='异常退出',错误=f'{type(e).__name__}: {e}')
        (CONTROL/'最近异常.txt').write_text(traceback.format_exc(),encoding='utf-8'); raise
    finally:
        LOCK.unlink(missing_ok=True)
        if guard: guard(0x80000000)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--继续',action='store_true'); main(p.parse_args().继续)
