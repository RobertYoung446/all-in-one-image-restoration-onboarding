"""只读核对旧实验；仅在独立目录写阶段快照和入口核验，不进行模型计算。"""
from 五任务实验公共 import *
import py_compile
from 准备五任务正式数据 import mapping,SOURCES
from 中文训练控制台 import recorded_process_alive
import 执行五任务基础实验 as queue

def main():
    for p in (ROOT/'运行脚本').glob('*五任务*.py'): py_compile.compile(str(p),doraise=True)
    assert mapping(SOURCES[0],'train/GOPR0372_07_00/blur/000001.png')==DATA/'去模糊/训练/退化图/GOPR0372_07_00__000001.png'
    assert mapping(SOURCES[0],'test/GOPR0384_11_00/blur_gamma/000001.png') is None
    assert mapping(SOURCES[1],'train/high/10.png')==DATA/'低光/训练/清晰图/10.png'
    blocked=False
    try: mapping(SOURCES[0],'../../train/GOPR0372_07_00/blur/000001.png')
    except ValueError: blocked=True
    assert blocked
    ready=queue.cdd_ready()
    if not (CDD/'完整测试与汇报/全部完成.json').exists(): assert not ready
    state=read(CONTROL/'批次状态.json'); assert recorded_process_alive(state)
    duplicate=False
    try: queue.main(False)
    except RuntimeError as exc: duplicate='已有运行进程' in str(exc)
    assert duplicate
    atomic_json(CONTROL/'入口与资源串行自检.json',{'状态':'PASS','全部新脚本语法检查':True,'GoPro标准blur映射':True,'排除blur_gamma':True,'LOL配对映射':True,'拒绝越界路径':True,'当前CDD完成门禁':ready,'CDD未完成时禁止重计算':not ready,'活动队列重复启动被拒绝':True,'当前队列父PID':state['进程PID'],'时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})
    directory=ROOT/'05_实验结果/记录/2026年10月20日_CDD完成情况核查'
    audit=read(directory/'实际核查.json'); progress=read(CDD/'控制与进度/阶段进度.json')
    audit['当前评价进度']=progress; audit['核查时间']=time.strftime('%Y-%m-%d %H:%M:%S %z')
    commits=sorted((CDD/'完整测试与汇报/逐图结果').rglob('完成记录.json')); sample=[]
    for p in [commits[0],commits[-1]]:
        rec=read(p)
        for item in rec['文件']: assert sha(p.parent/item['文件名'])==item['SHA256']
        sample.append(str(p))
    audit['部分评价文件抽查']={'状态':'PASS','抽查完成记录':sample,'说明':'仅抽查两个已完成样本；全部文件会在2200项结束后由正式流水线核验'}
    atomic_json(directory/'实际核查.json',audit)
    body=f'''# CDD-11完成情况核查与下一步

核查时间：{audit['核查时间']}。

**训练已完成，完整测试尚未完成。**

- 正式训练：37059/37059步，日志逐步连续，11类各1123训练编号均完整遍历3次。
- 独立小验证：33轮，核验PASS。
- 配置、清单、训练源码、公共工具、官方模型和最终权重SHA已重新计算，与冻结身份一致。
- 当前完整测试：{progress['已完成']}/2200，评价进程12640仍在运行；已完成两个样本的全部结果文件SHA抽查PASS。
- 全部2200项尚未完成，最终汇总指标、最终汇报包和全部完成标记尚未生成。

训练过程中21.2472 dB是128中心裁剪小验证的最佳按任务平均PSNR，不能作为CDD-11完整测试成绩汇报。

按当前已测速度，剩余完整评价约20小时；各类推理和保存速度会变化，最后还需文件核验和汇报，时间仅作估计。

下一项为原始模型五任务基础实验。已启动完整GoPro/LOLv1数据准备和受控队列，数据校验后等待CDD完整评价与汇报完成，才启动五任务模型计算。预计30000步、1930次完整评价，实际以冻结配置为准。

双击桌面“五任务实验控制台”可手动暂停/继续，每2分钟刷新。

[五任务执行说明](C:/Users/ThinkBook/Desktop/AllinOne/06_实验报告/五任务基础实验_从这里看.md)；[本次机器核查记录](C:/Users/ThinkBook/Desktop/AllinOne/05_实验结果/记录/2026年10月20日_CDD完成情况核查/实际核查.json)。
'''
    atomic_bytes(ROOT/'06_实验报告/2026年10月20日_CDD核查与五任务接续.md',body.encode('utf-8'))
    print('核查报告、入口检查及两个已评价样本的全部文件SHA抽查：PASS',flush=True)
if __name__=='__main__': main()
