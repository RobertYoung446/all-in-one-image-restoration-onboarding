"""先准备完整数据，等待CDD评价完成，再串行运行原始五任务训练和完整评价。"""
from 五任务实验公共 import *
import argparse, ctypes, subprocess, sys, traceback, uuid
from 中文训练控制台 import recorded_process_alive,shared_json
from 五任务错误信息 import child_error
BATCH=CONTROL/'批次状态.json'
LOCK=CONTROL/'批次运行锁.json'
MANUAL=CONTROL/'训练控制'
TRAIN_MEMORY_GIB=7
# 2026-10-24：按用户要求降低启动门槛；仍沿用原整图评价和逐图保存。
IMAGE_MEMORY_GIB=7
def child_alive(s): return recorded_process_alive({'进程PID':s.get('子进程PID'),'开始Unix时间':s.get('子进程开始Unix时间')})
def memory_available():
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','total_page','available_page','total_virtual','available_virtual','extended']]
    m=Memory(); m.length=ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): raise ctypes.WinError()
    return m.available
def cdd_ready():
    done=CDD/'完整测试与汇报/全部完成.json'; proof=CDD/'完整测试与汇报/完整评价核验.json'
    if not done.exists() or not proof.exists(): return False
    a,b=read(done),read(proof)
    batch=shared_json(CDD/'控制与进度/批次状态.json') or {}
    return (a.get('状态')=='全部完成' and a.get('完整测试对数')==2200 and b.get('状态')=='PASS' and b.get('实际评价数')==2200 and not child_alive(batch) and not recorded_process_alive(batch))
def main(resume=False):
    CONTROL.mkdir(parents=True,exist_ok=True)
    old=shared_json(BATCH) or {}
    if recorded_process_alive(old) or child_alive(old) or recorded_process_alive(shared_json(MANUAL/'手动控制状态.json')): raise RuntimeError('五任务已有运行进程，禁止重复启动')
    state={'状态':'运行中','阶段':'启动','进程PID':os.getpid(),'开始Unix时间':time.time(),'解释器':sys.executable,'训练内存门槛GiB':TRAIN_MEMORY_GIB,'整图内存门槛GiB':IMAGE_MEMORY_GIB}
    for _ in range(2):
        try: fd=os.open(str(LOCK),os.O_CREAT|os.O_EXCL|os.O_WRONLY); break
        except FileExistsError:
            if recorded_process_alive(shared_json(LOCK)): raise RuntimeError('五任务队列已有活动锁')
            LOCK.unlink()
    else: raise RuntimeError('无法取得队列锁')
    with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump(state,f,ensure_ascii=False)
    if resume: (CONTROL/'请求暂停.txt').unlink(missing_ok=True)
    def publish(stage,**extra):
        state.update({'阶段':stage,'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),**extra}); atomic_json(BATCH,state)
    def forward_pause():
        s=shared_json(MANUAL/'手动控制状态.json')
        if s and recorded_process_alive(s): atomic_json(MANUAL/'暂停请求.json',{'进程PID':s['进程PID'],'控制令牌':s['控制令牌'],'实验编号':EXP})
    def run(script,args=()):
        check_pause(); cmd=[sys.executable,'-X','utf8','-u',str(ROOT/'运行脚本'/script),*map(str,args)]
        with (CONTROL/'批次运行输出.log').open('a',encoding='utf-8') as log:
            offset=log.tell()
            log.write('\n['+time.strftime('%Y-%m-%d %H:%M:%S')+'] 开始阶段：'+script+'\n'); log.flush()
            p=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            publish(script,子进程PID=p.pid,子进程开始Unix时间=time.time(),实际命令=cmd,等待用途=None,所需可用内存GiB=None,重计算尚未启动=False)
            while p.poll() is None:
                if paused(): forward_pause()
                time.sleep(1)
            publish(script,子进程PID=None,最近退出码=p.returncode)
            log.write('['+time.strftime('%Y-%m-%d %H:%M:%S')+'] 阶段结束：'+script+'，退出码'+str(p.returncode)+'\n'); log.flush()
            check_pause()
            if p.returncode:
                detail=child_error(CONTROL,p.pid,offset)
                publish(script,失败阶段=script,失败子进程PID=p.pid,错误原因=detail['原因'],建议操作=detail.get('建议','查看错误日志，处理后点击开始 / 继续'),错误详情文件=str(CONTROL/'阶段错误详情.json'))
                raise RuntimeError(f"{script}执行失败：{detail['原因']}")
    def wait_heavy(required,purpose):
        while True:
            check_pause()
            ready=cdd_ready(); free=memory_available()
            if ready and free>=required: return
            p=shared_json(CDD/'控制与进度/阶段进度.json') or {}
            publish('等待CDD完整测试与汇报完成' if not ready else '等待足够空闲内存',CDD已评价=p.get('已完成'),CDD目标=p.get('目标'),可用内存GiB=round(free/1024**3,2),所需可用内存GiB=required/1024**3,等待用途=purpose,重计算尚未启动=True)
            for _ in range(30): check_pause(); time.sleep(1)
    guard=ctypes.WinDLL('kernel32').SetThreadExecutionState
    guard(0x80000001)
    try:
        # 接管先启动的数据准备进程，严禁两个写入者并行下载同一个包。
        stage=shared_json(CONTROL/'阶段进度.json') or {}
        if stage.get('进程PID')!=os.getpid() and recorded_process_alive(stage):
            publish('等待已有数据准备进程退出',子进程PID=stage['进程PID'],子进程开始Unix时间=stage['开始Unix时间'])
            while recorded_process_alive(stage): check_pause(); time.sleep(1)
            publish('已有数据准备进程已退出',子进程PID=None)
        if not (MANIFEST.parent/'数据完整性核验.json').exists(): run('准备五任务正式数据.py')
        p=read(MANIFEST.parent/'数据完整性核验.json')
        if p['配置SHA256']!=sha(CFG) or p['清单SHA256']!=sha(MANIFEST): raise ValueError('冻结配置或数据清单改变')
        wait_heavy(TRAIN_MEMORY_GIB*1024**3,'五任务启动或继续训练')
        def train(extra=()): run('手动训练入口.py',['--配置',CFG,'--控制令牌',uuid.uuid4().hex,'--控制目录',MANUAL,'--实验段名','五任务基础实验_'+time.strftime('%Y%m%d_%H%M%S'),*extra])
        if not (WEIGHTS/'最新断点.pth').exists(): train(['--本段步数','5'])
        if not (BASE/'整图启动检查/完整评价核验.json').exists():
            wait_heavy(IMAGE_MEMORY_GIB*1024**3,'五任务整图启动检查'); run('评价五任务正式模型.py',['--启动检查'])
        s=shared_json(TRAIN_OUT/'运行状态.json') or {}
        if s.get('状态')!='预算训练结束' or s.get('实际训练步数')!=read(CFG)['总训练步数']:
            wait_heavy(TRAIN_MEMORY_GIB*1024**3,'五任务持续训练'); train()
        if not (OUT/'全部完成.json').exists():
            wait_heavy(IMAGE_MEMORY_GIB*1024**3,'五任务1930次完整整图评价'); run('评价五任务正式模型.py')
        done=read(OUT/'全部完成.json')
        if done.get('状态')!='全部完成' or done['完整测试对数']!=len(read(MANIFEST)['测试']): raise ValueError('没有真实完整评价凭据')
        publish('五任务训练、完整测试与汇报均已完成',状态='全部完成',子进程PID=None,结果目录=str(OUT))
    except PauseRequested:
        publish('已保存，可随时继续',状态='已暂停',子进程PID=None)
    except BaseException as exc:
        publish('需要检查日志后继续',状态='异常退出',错误=f'{type(exc).__name__}: {exc}')
        atomic_bytes(CONTROL/'最近异常.txt',traceback.format_exc().encode('utf-8')); raise
    finally:
        LOCK.unlink(missing_ok=True); guard(0x80000000)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--继续',action='store_true'); main(p.parse_args().继续)
