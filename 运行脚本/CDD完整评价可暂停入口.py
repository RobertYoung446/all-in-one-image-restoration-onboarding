"""保留原评价脚本字节及身份；在汇报文件边界补充安全暂停。"""
from CDD11实验公共 import *
import argparse,contextlib,functools,importlib.util,types,zipfile

@contextlib.contextmanager
def report_boundaries(core,check=check_pause):
    """仅汇报期间检查暂停；推理和逐图原子提交逻辑保持原样。"""
    old={name:getattr(core,name) for name in ['atomic_bytes','atomic_json','write_csv','csv_rows','sha','shutil','zipfile']}
    def checked(fn):
        @functools.wraps(fn)
        def call(*args,**kwargs): check(); return fn(*args,**kwargs)
        return call
    class PausableZip(old['zipfile'].ZipFile):
        def write(self,*args,**kwargs): check(); return super().write(*args,**kwargs)
        def testzip(self): check(); result=super().testzip(); check(); return result
    try:
        for name in ['atomic_bytes','atomic_json','write_csv','csv_rows','sha']: setattr(core,name,checked(old[name]))
        core.shutil=types.SimpleNamespace(copy2=checked(old['shutil'].copy2))
        core.zipfile=types.SimpleNamespace(ZipFile=PausableZip,ZIP_DEFLATED=old['zipfile'].ZIP_DEFLATED)
        yield
    finally:
        for name,value in old.items(): setattr(core,name,value)

def main(smoke=False):
    check_pause()
    source=ROOT/'运行脚本/评价CDD十一类正式模型.py'
    spec=importlib.util.spec_from_file_location('CDD原始冻结评价核心',source)
    core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    original_report=core.report
    def report(root,rows,ident):
        check_pause(); status('生成CDD完整评价汇报',已完成=2200,目标=2200)
        with report_boundaries(core): return original_report(root,rows,ident)
    core.report=report
    record={'用途':'控制层修复；仅在汇报安全文件边界检查暂停，不改变图像、指标、权重或已冻结评价身份','进程PID':os.getpid(),'开始Unix时间':PROCESS_START,'原评价脚本SHA256':sha(source),'原公共脚本SHA256':sha(ROOT/'运行脚本/CDD11实验公共.py'),'可暂停入口SHA256':sha(__file__),'时间':time.strftime('%Y-%m-%d %H:%M:%S %z')}
    atomic_json(CONTROL/'评价入口状态.json',{'状态':'运行中',**record})
    if not smoke:
        patch=OUT/'控制补丁记录'; patch.mkdir(parents=True,exist_ok=True)
        atomic_json(patch/f'控制入口_{os.getpid()}_{int(PROCESS_START)}.json',record)
        atomic_bytes(patch/('可暂停入口_'+record['可暂停入口SHA256'][:12]+'.py'),Path(__file__).read_bytes())
    try:
        core.evaluate(smoke=smoke)
        atomic_json(CONTROL/'评价入口状态.json',{'状态':'评价与汇报完成',**record})
    except PauseRequested:
        count=sum(1 for _ in (OUT/'逐图结果').glob('*/*/完成记录.json'))
        status('CDD已安全暂停',已完成=count,目标=2200)
        atomic_json(CONTROL/'评价入口状态.json',{'状态':'已安全暂停','已保存图像':count,**record})
        print(f'CDD完整评价与汇报已安全暂停，保留{count}张已提交结果，可继续。',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--启动检查',action='store_true'); main(parser.parse_args().启动检查)
