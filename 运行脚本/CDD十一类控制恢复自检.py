"""独立32图块测试实际手动暂停与续训、11类采样和保存，不混入正式实验。"""
from CDD11实验公共 import *
import subprocess,sys,uuid

def main():
    path=BASE/'独立控制恢复自检'; path.mkdir(parents=True,exist_ok=True)
    exp='CDD十一类_独立暂停续训自检'
    result=ROOT/'05_实验结果/记录'/exp
    if (path/'完成核验.json').exists(): return
    old=Path('E:/图像复原实验资源/实验数据/CDD-11小样本/训练')
    train={CN[g]:[{'任务':CN[g],'退化图':str(old/CN[g]/n),'清晰图':str(old/'清晰图'/n)} for n in ('00009.png','00011.png')] for g in COMBOS}
    val=[train[CN[g]][0] for g in COMBOS]
    m=path/'独立自检清单.json'; c=path/'独立自检配置.json'
    atomic_json(m,{'训练':train,'验证':val})
    atomic_json(c,{'实验编号':exp,'启用提示层':[1,2,3],'数据清单':str(m),'随机种子':42,'图块':32,'批大小':1,'线程':8,'学习率':2e-4,'最低学习率':1e-6,'预热步数':0,'总训练步数':22,'保存间隔':5,'验证间隔':22,'验证裁剪':32})
    control=path/'手动控制';control.mkdir(exist_ok=True)
    def launch():
        token=uuid.uuid4().hex
        cmd=[sys.executable,'-X','utf8','-u',str(ROOT/'运行脚本/手动训练入口.py'),'--配置',str(c),'--控制令牌',token,'--控制目录',str(control),'--实验段名','CDD控制回归_'+str(time.time_ns())]
        with (path/'启动输出.log').open('a',encoding='utf-8') as log: return subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    process=launch(); pause_step=None
    for _ in range(180):
        if process.poll() is not None: break
        try:
            s=read(control/'手动控制状态.json'); r=read(result/'运行状态.json')
            if r.get('实际训练步数',0)>=3:
                atomic_json(control/'暂停请求.json',{'进程PID':s['进程PID'],'控制令牌':s['控制令牌'],'实验编号':exp});break
        except (OSError,ValueError):pass
        time.sleep(.25)
    if process.wait(timeout=60)!=0: raise RuntimeError('暂停回归子进程失败')
    first=read(result/'运行状态.json'); pause_step=first['实际训练步数']
    if first['状态']!='分段暂停' or not 3<=pause_step<22 or first['最后断点步数']!=pause_step: raise RuntimeError('没有在预算前安全保存暂停')
    before=csv_rows(result/'训练日志.csv')
    resumed=launch()
    if resumed.wait(timeout=120)!=0: raise RuntimeError('续训回归子进程失败')
    final=read(result/'运行状态.json'); after=csv_rows(result/'训练日志.csv')
    if final['状态']!='预算训练结束' or final['实际训练步数']!=22 or after[:len(before)]!=before: raise RuntimeError('续训未达到目标或改写旧日志')
    if [int(r['步数']) for r in after]!=list(range(1,23)): raise RuntimeError('续训日志不连续')
    if {r['任务'] for r in after}!=set(CN[g] for g in COMBOS): raise RuntimeError('11类采样不全')
    atomic_json(path/'完成核验.json',{'状态':'PASS','暂停时实际步数':pause_step,'续训最终步数':22,'原日志保持一致':True,'采样覆盖11类':True,'说明':'独立32图块工程自检；不是正式训练结果'})
    print(json.dumps(read(path/'完成核验.json'),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
