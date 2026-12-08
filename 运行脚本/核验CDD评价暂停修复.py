"""验证控制按钮、汇报边界和真实正式评价暂停续测，最后保留暂停状态。"""
from CDD11实验公共 import *
import contextlib,importlib.util,py_compile,shutil,types,zipfile
import CDD评价控制 as control
from 中文训练控制台 import shared_json

def report_test(directory):
    spec=importlib.util.spec_from_file_location('CDD暂停入口自检',ROOT/'运行脚本/CDD完整评价可暂停入口.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    directory.mkdir(parents=True,exist_ok=True)
    one=directory/'第一份.txt'; two=directory/'第二份.txt'; one.write_text('第一份',encoding='utf-8'); two.write_text('第二份',encoding='utf-8')
    core=types.SimpleNamespace(atomic_bytes=atomic_bytes,atomic_json=atomic_json,write_csv=write_csv,csv_rows=csv_rows,sha=sha,shutil=shutil,zipfile=zipfile)
    old=vars(core).copy(); calls=[0]
    class TestPause(Exception): pass
    def check():
        calls[0]+=1
        if calls[0]==2: raise TestPause()
    stopped=False
    try:
        with module.report_boundaries(core,check):
            with core.zipfile.ZipFile(directory/'汇报边界自检.zip','w') as z:
                z.write(one,one.name); z.write(two,two.name)
    except TestPause: stopped=True
    assert stopped and all(getattr(core,n) is fn for n,fn in old.items())
    with module.report_boundaries(core,lambda:None):
        with core.zipfile.ZipFile(directory/'汇报边界自检.zip','w') as z: z.write(one,one.name); z.write(two,two.name)
    with zipfile.ZipFile(directory/'汇报边界自检.zip') as z: assert z.testzip() is None and set(z.namelist())=={one.name,two.name}
    return {'汇报ZIP文件边界暂停':True,'暂停后原函数恢复':True,'继续后ZIP完整且CRC通过':True}

def main():
    for name in ['CDD评价控制.py','CDD完整评价可暂停入口.py','执行CDD十一类基础实验.py','五任务实验控制台.py','CDD十一类实验控制台.py']: py_compile.compile(str(ROOT/'运行脚本'/name),doraise=True)
    directory=CONTROL/'评价暂停续测修复核验'; directory.mkdir(exist_ok=True)
    results=report_test(directory/'独立汇报边界自检')
    state=control.snapshot()
    if state['活动'] or state['状态']!='已暂停': raise RuntimeError('真实核验要求当前CDD已安全暂停')
    start=state['已保存图像']; old=read(CONTROL/'评价控制修复前快照.json')
    assert sha(ROOT/'运行脚本/评价CDD十一类正式模型.py')==old['评价脚本SHA256']
    assert sha(ROOT/'运行脚本/CDD11实验公共.py')==old['公共脚本SHA256']
    assert sha(OUT/'实验身份.json')==old['已有评价身份SHA256']
    saved={str(p.relative_to(OUT)):sha(p) for p in (OUT/'逐图结果').glob('*/*/完成记录.json')}
    atomic_json(directory/'恢复前快照.json',{'已保存':start,'已有完成记录SHA':saved,'评价身份SHA256':old['已有评价身份SHA256']})
    from 五任务实验控制台 import Window
    window=Window(); window.root.withdraw()
    try:
        assert str(window.cdd_resume['state'])=='normal' and str(window.cdd_pause['state'])=='disabled'
        window.resume_cdd(); window.root.update()
        assert str(window.cdd_resume['state'])=='disabled'
        print(f'通过新控制台继续CDD，恢复前已保存{start}张。',flush=True)
        deadline=time.monotonic()+600; last=0; seen_wrapper=False
        while time.monotonic()<deadline:
            window.root.update()
            batch=control.safe(control.BATCH); stage=control.safe(CONTROL/'阶段进度.json')
            seen_wrapper=seen_wrapper or batch.get('阶段')=='CDD完整评价可暂停入口.py'
            if stage.get('进程PID')==batch.get('子进程PID') and stage.get('已完成',0)>start:
                window.pause_cdd(); window.root.update(); print('已生成新的正式评价结果，再次通过控制台保存暂停。',flush=True); break
            if batch.get('状态')=='异常退出': raise RuntimeError('继续评价异常：'+str(batch.get('错误')))
            if time.monotonic()-last>15:
                print('等待恢复并核验已保存结果：',batch.get('阶段'),stage.get('已完成'),flush=True); last=time.monotonic()
            time.sleep(.5)
        else:
            window.pause_cdd(); raise TimeoutError('续测核验等待超时，已再次请求安全暂停')
        end=time.monotonic()+180
        while time.monotonic()<end:
            window.root.update(); state=control.snapshot()
            if not state['活动']: break
            time.sleep(1)
        else: raise TimeoutError('评价未在安全边界退出，保留已发暂停请求')
        window.refresh()
        assert state['状态']=='已暂停' and state['已保存图像']>start and seen_wrapper
        assert str(window.cdd_resume['state'])=='normal' and str(window.cdd_pause['state'])=='disabled'
        for relative,digest in saved.items(): assert sha(OUT/relative)==digest,'原有完成记录被改写'
        assert sha(OUT/'实验身份.json')==old['已有评价身份SHA256']
        assert sha(ROOT/'运行脚本/评价CDD十一类正式模型.py')==old['评价脚本SHA256'] and sha(ROOT/'运行脚本/CDD11实验公共.py')==old['公共脚本SHA256']
        persisted=csv_rows(OUT/'逐图指标.csv')
        assert [int(r['序号']) for r in persisted]==list(range(1,state['已保存图像']+1))
        record={'状态':'PASS','修复原因':'五任务窗口原暂停只作用于五任务目录；新增独立CDD按钮并共享控制桥','首次安全暂停已保存':start,'真实继续后最终安全暂停已保存':state['已保存图像'],'原有完成记录逐一SHA保持一致':True,'原评价脚本与公共工具SHA不变':True,'已有正式评价身份SHA不变':True,'逐图CSV连续且与已提交图像一致':True,'继续按钮暂停后恢复可用':True,'重计算期间继续按钮禁用':True,'真实通过新评价控制入口续测':True,'最终评价进程已退出并释放内存':True,'汇报边界独立核验':results,'最终状态':'已暂停','完成时间':time.strftime('%Y-%m-%d %H:%M:%S %z')}
        atomic_json(directory/'修复核验.json',record); print(json.dumps(record,ensure_ascii=False,indent=2),flush=True)
    finally: window.root.destroy()
if __name__=='__main__': main()
