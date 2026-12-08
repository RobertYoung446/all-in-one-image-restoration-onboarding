"""Codex直接执行：复用已有前缀，固定作者版本分段并行续传，完整SHA后原子提交。"""
from 五任务实验公共 import *
from 准备五任务正式数据 import SOURCES
from GoPro下载互斥 import archive_lock
from 中文训练控制台 import shared_json,recorded_process_alive
import argparse,concurrent.futures,contextlib,ctypes,shutil,signal,sys,threading,traceback
import requests

DIRECT=BASE/'Codex直接下载'
PARTS=DIRECT/'分段数据'
ENTRY=SOURCES[0]
TARGET=BASE/'固定版本压缩包'/ENTRY['本地']
CHUNK=16*1024**2
STOP=threading.Event()
SOURCE='https://huggingface.co/datasets/'+ENTRY['库']+'/resolve/'+ENTRY['版本']+'/'+ENTRY['文件']
OWNER=DIRECT/'运行状态.json'
START=time.time()
LOCAL=threading.local()

class DownloadStopped(Exception): pass
def check_stop():
    if STOP.is_set() or (DIRECT/'请求暂停.txt').exists(): raise DownloadStopped('Codex下载已请求安全暂停')
def segment_path(item): return PARTS/f'第{item["编号"]:04d}段.bin'
def session():
    if not hasattr(LOCAL,'session'):
        LOCAL.session=requests.Session()
        LOCAL.session.headers['User-Agent']='Codex-GoPro-Downloader/1.0'
    return LOCAL.session

def download_segment(item):
    path=segment_path(item); length=item['结束']-item['起点']+1
    commit=path.with_suffix('.完成.json')
    if path.exists() and path.stat().st_size>length: raise ValueError('分段文件长度异常，保留文件检查')
    if commit.exists():
        saved=read(commit)
        if saved['区间']!=item or not path.exists() or path.stat().st_size!=length or sha(path)!=saved['SHA256']: raise ValueError('已完成分段身份不符')
        return item
    for attempt in range(40):
        check_stop(); pos=path.stat().st_size if path.exists() else 0
        if pos==length: break
        start=item['起点']+pos
        try:
            # 每个起点使用不同查询键，避免代理缓存错误复用带范围约束的重定向。
            url=SOURCE+f'?download=true&codex_range={start}-{item["结束"]}&retry={attempt}'
            with session().get(url,headers={'Range':f'bytes={start}-{item["结束"]}','Accept-Encoding':'identity'},stream=True,timeout=(15,35)) as r:
                r.raise_for_status()
                expected=f'bytes {start}-{item["结束"]}/{ENTRY["字节"]}'
                if r.status_code!=206 or r.headers.get('Content-Range')!=expected: raise ValueError('服务器未正确返回请求范围，拒绝拼接')
                if r.headers.get('Content-Encoding','identity') not in ('','identity'): raise ValueError('不接受压缩传输改变字节区间')
                with path.open('ab') as f:
                    for data in r.iter_content(64*1024):
                        check_stop()
                        if not data: continue
                        if pos+len(data)>length: raise ValueError('分段响应超出长度')
                        f.write(data); pos+=len(data)
                    f.flush(); os.fsync(f.fileno())
            if pos==length: break
        except (requests.RequestException,ValueError) as exc:
            # 不记录可能包含签名参数的重定向URL。
            print(f'第{item["编号"]}段重试{attempt+1}：{type(exc).__name__}',flush=True)
            if attempt==39: raise RuntimeError(f'第{item["编号"]}段重试用尽；已下载内容保留') from None
            for _ in range(min(10,attempt+1)): check_stop(); time.sleep(1)
    if not path.exists() or path.stat().st_size!=length: raise ValueError('分段未完整下载')
    atomic_json(commit,{'区间':item,'字节':length,'SHA256':sha(path),'固定版本':ENTRY['版本']})
    return item

def assemble(plan):
    check_stop()
    prefix=plan['复用前缀字节']
    if TARGET.stat().st_size!=prefix or sha(TARGET)!=plan['复用前缀SHA256']: raise ValueError('原有前缀发生变化，拒绝混用')
    merged=DIRECT/'完整数据包合并中.zip'
    with merged.open('wb') as dest:
        for source in [TARGET]+[segment_path(item) for item in plan['区间']]:
            check_stop()
            with source.open('rb') as src:
                while True:
                    check_stop(); b=src.read(4*1024**2)
                    if not b: break
                    dest.write(b)
            publish('合并已下载分段',已合并字节=dest.tell(),已下载字节=ENTRY['字节'])
        dest.flush(); os.fsync(dest.fileno())
    if merged.stat().st_size!=ENTRY['字节']: raise ValueError('合并后长度不符')
    publish('全包SHA256核验',已下载字节=ENTRY['字节'])
    digest=sha(merged)
    if digest!=ENTRY['SHA256']: raise ValueError('作者LFS SHA256不一致；保留分段和原始前缀，未覆盖原文件')
    from 安全续训入口 import replace_with_retry
    replace_with_retry(merged,TARGET)
    atomic_json(TARGET.with_suffix('.核验.json'),{'状态':'PASS',**ENTRY,'下载方式':'Codex直接16路分段续传','复用前缀字节':prefix,'完成时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})
    atomic_json(DIRECT/'下载完成.json',{'状态':'全部完成','文件':str(TARGET),'字节':TARGET.stat().st_size,'作者SHA256':digest,'原有前缀保留复用':True,'完成时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})

def publish(stage,**values):
    record={'状态':'运行中','阶段':stage,'进程PID':os.getpid(),'开始Unix时间':START,'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z'),'总字节':ENTRY['字节'],'下载方式':'Codex直接分段并行',**values}
    atomic_json(OWNER,record)
    atomic_json(CONTROL/'阶段进度.json',record)
    if '已下载字节' in values:
        atomic_json(CONTROL/'GoPro下载进度.json',{'已下载字节':values['已下载字节'],'总字节':ENTRY['字节'],'每秒字节':values.get('每秒字节',0),'更新时间':time.time(),'来源':'Codex直接分段下载','进程PID':os.getpid()})

def main(workers):
    DIRECT.mkdir(parents=True,exist_ok=True); PARTS.mkdir(exist_ok=True)
    batch=shared_json(CONTROL/'批次状态.json') or {}
    child={'进程PID':batch.get('子进程PID'),'开始Unix时间':batch.get('子进程开始Unix时间')}
    if recorded_process_alive(batch) or recorded_process_alive(child): raise RuntimeError('五任务队列仍在运行，请先让当前数据写入者安全退出')
    if shutil.disk_usage(DIRECT).free<22*1024**3: raise OSError('需要至少22GiB空间保留前缀、分段与合并包')
    guard=ctypes.WinDLL('kernel32').SetThreadExecutionState; guard(0x80000001)
    def interrupt(signum,frame): STOP.set()
    signal.signal(signal.SIGINT,interrupt); signal.signal(signal.SIGTERM,interrupt)
    try:
        with archive_lock():
            if TARGET.exists() and TARGET.stat().st_size==ENTRY['字节'] and sha(TARGET)==ENTRY['SHA256']:
                atomic_json(TARGET.with_suffix('.核验.json'),{'状态':'PASS',**ENTRY}); publish('完整包已存在并通过SHA',状态='全部完成',已下载字节=ENTRY['字节']); return
            plan_path=DIRECT/'分段方案.json'
            if plan_path.exists():
                plan=read(plan_path)
                if plan['固定版本']!=ENTRY['版本'] or plan['预期SHA256']!=ENTRY['SHA256'] or TARGET.stat().st_size!=plan['复用前缀字节']: raise ValueError('已保存的下载方案或原有前缀长度不一致')
            else:
                size=TARGET.stat().st_size if TARGET.exists() else 0
                if not TARGET.exists(): TARGET.touch()
                if size>ENTRY['字节']: raise ValueError('目标文件大于固定长度')
                items=[{'编号':i+1,'起点':a,'结束':min(a+CHUNK,ENTRY['字节'])-1} for i,a in enumerate(range(size,ENTRY['字节'],CHUNK))]
                plan={'固定版本':ENTRY['版本'],'预期SHA256':ENTRY['SHA256'],'复用前缀字节':size,'复用前缀SHA256':sha(TARGET),'每段字节':CHUNK,'区间':items}
                atomic_json(plan_path,plan)
            before=plan['复用前缀字节']+sum(min(segment_path(i).stat().st_size,i['结束']-i['起点']+1) for i in plan['区间'] if segment_path(i).exists())
            publish('Codex分段并行下载',已下载字节=before,并行连接=workers,分段数=len(plan['区间']))
            began=time.monotonic(); last_time=began; last_bytes=before; printed=0
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures=[pool.submit(download_segment,item) for item in plan['区间']]
                while not all(f.done() for f in futures):
                    check_stop()
                    for f in futures:
                        if f.done() and f.exception(): STOP.set(); raise f.exception()
                    now=time.monotonic()
                    count=plan['复用前缀字节']+sum(min(segment_path(i).stat().st_size,i['结束']-i['起点']+1) for i in plan['区间'] if segment_path(i).exists())
                    if now-last_time>=3:
                        speed=(count-last_bytes)/(now-last_time); average=(count-before)/max(1,now-began)
                        publish('Codex分段并行下载',已下载字节=count,每秒字节=speed,平均每秒字节=average,并行连接=workers,完成分段=sum(f.done() and f.exception() is None for f in futures),分段数=len(futures),预计剩余秒=(ENTRY['字节']-count)/average if average else None)
                        last_time,last_bytes=now,count
                    if now-printed>=15:
                        print(f'Codex直接下载：{count/1024**3:.3f}/{ENTRY["字节"]/1024**3:.3f} GiB；本次平均 {(count-before)/max(1,now-began)/1024**2:.2f} MiB/s；{workers}路',flush=True); printed=now
                    time.sleep(1)
                for f in futures: f.result()
            assemble(plan)
            publish('完整包下载与作者SHA256核验完成',状态='全部完成',已下载字节=ENTRY['字节'])
            print('GoPro完整下载并通过作者SHA256：'+str(TARGET),flush=True)
    except DownloadStopped:
        STOP.set(); publish('Codex下载安全暂停，分段均保留',状态='已暂停'); print('Codex下载已安全暂停；重新运行同一脚本即可继续。',flush=True)
    except BaseException as exc:
        STOP.set(); publish('下载异常，已有数据保留',状态='异常退出',错误=type(exc).__name__+': '+str(exc)[:160])
        raise
    finally: guard(0x80000000)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--连接数',type=int,default=16); args=parser.parse_args()
    if not 1<=args.连接数<=32: raise ValueError('连接数应在1至32')
    main(args.连接数)
