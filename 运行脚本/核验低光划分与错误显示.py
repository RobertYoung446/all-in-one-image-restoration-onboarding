"""合成样本验证同GT完整留出、错误传递和GUI原因显示，不运行模型。"""
from 五任务实验公共 import *
from 低光重复分组 import close_holdout_groups
from 五任务错误信息 import last_error,child_error,display_error
import py_compile,tempfile

def main():
    for name in ['低光重复分组.py','五任务错误信息.py','准备五任务正式数据.py','执行五任务基础实验.py','五任务实验控制台.py']: py_compile.compile(str(ROOT/'运行脚本'/name),doraise=True)
    def row(name,h): return {'任务':'低光增强','清晰图':name,'GT像素SHA256':h}
    original=[row('699','相同GT'),row('700','相同GT'),row('其他','其他GT')]; held=[row('698','相同GT')]
    a,b,m=close_holdout_groups(original,held)
    assert a==[original[2]] and len(b)==3 and len(m)==2 and len(original)==3 and len(held)==1
    a2,b2,m2=close_holdout_groups(a,b); assert a2==a and b2==b and not m2
    assert not {r['GT像素SHA256'] for r in a}&{r['GT像素SHA256'] for r in b}
    directory=Path(tempfile.mkdtemp(prefix='错误传递_',dir=CONTROL))
    log=directory/'批次运行输出.log'; prior='ValueError: 历史错误\n'; log.write_text(prior+'Traceback:\nValueError: 最新根本原因\n',encoding='utf-8')
    assert child_error(directory,123,len(prior.encode('utf-8')))['原因']=='ValueError: 最新根本原因'
    atomic_json(directory/'阶段错误详情.json',{'进程PID':123,'原因':'训练与验证3组重复','建议':'按GT完整分组'})
    assert child_error(directory,123)['原因']=='训练与验证3组重复'
    assert child_error(directory,124,len(prior.encode('utf-8')))['原因']=='ValueError: 最新根本原因'
    assert display_error({'状态':'运行中','错误原因':'旧错误'},directory)==''
    assert display_error({'状态':'异常退出','错误原因':'具体原因'},directory)=='具体原因'
    from 五任务实验控制台 import Window
    window=Window(); window.root.withdraw()
    try:
        assert 'CDD' in window.pipeline['text']
        text=window.text.get('1.0','end'); assert '五任务状态：' in text and 'CDD状态：全部完成' in text
        original_safe=window.safe
        window.safe=lambda p: {'状态':'异常退出','错误原因':'训练与验证3组重复','错误':'退出码1'} if Path(p)==CONTROL/'批次状态.json' else original_safe(p)
        window.refresh(); assert '训练与验证3组重复' in window.error_label['text'] and window.error_box.winfo_manager()=='pack'
        window.safe=original_safe; window.refresh()
    finally: window.root.destroy()
    atomic_json(CONTROL/'低光分组与错误显示自检.json',{'状态':'PASS','合成同GT组完整留出':True,'不修改原始输入清单':True,'重复执行幂等':True,'当前子进程错误优先于历史错误':True,'成功运行时隐藏旧报错':True,'GUI红色区域直接显示原因':True,'GUI启动与CDD完成状态显示':True,'说明':'合成入口核验，不代表真实数据核验已完成','时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})
    print('低光分组、错误传递、状态分离和GUI初始化：PASS',flush=True)
if __name__=='__main__': main()
