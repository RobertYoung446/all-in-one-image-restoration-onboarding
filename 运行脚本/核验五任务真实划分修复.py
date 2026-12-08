"""只读复核正式清单的分组、样本全集与固定测试规模，输出独立修复证明。"""
from 五任务实验公共 import *
from PIL import Image

def main():
    m=read(MANIFEST); proof=read(MANIFEST.parent/'数据完整性核验.json'); repair=read(MANIFEST.parent/'低光重复GT分组修复.json')
    assert proof['状态']=='PASS' and sha(MANIFEST)==proof['清单SHA256'] and sha(CFG)==proof['配置SHA256']
    a=m['训练']['低光增强']; b=[r for r in m['完整留出验证'] if r['任务']=='低光增强']
    actual={str(p) for p in (DATA/'低光/训练/清晰图').glob('*.png')}
    assert len(a)==459 and len(b)==26 and len(actual)==485
    assert {r['清晰图'] for r in a}|{r['清晰图'] for r in b}==actual
    assert not {r['清晰图'] for r in a}&{r['清晰图'] for r in b}
    train={r['GT像素SHA256'] for group in m['训练'].values() for r in group}; val={r['GT像素SHA256'] for r in m['完整留出验证']+m['验证']}; test={r['GT像素SHA256'] for r in m['测试']}
    assert not train&val and not train&test and not val&test
    assert len(m['测试'])==1930 and len([r for r in m['测试'] if r['任务']=='低光增强'])==15
    assert {Path(r['清晰图']).stem for r in repair['移动清单']}=={'699','700','701','727','728','762'}
    for names in [('698','699','700','701'),('726','727','728'),('761','762')]:
        hashes=set()
        for name in names:
            with Image.open(DATA/f'低光/训练/清晰图/{name}.png') as im:
                rgb=im.convert('RGB'); hashes.add(hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest())
        assert len(hashes)==1
    prior=read(ROOT/'05_实验结果/配置/正式三任务_数据清单.json')
    for task in ['去噪','去雨','去雾']:
        assert [(r['清晰图'],r.get('退化图')) for r in m['训练'][task]]==[(r['清晰图'],r.get('退化图')) for r in prior['训练'][task]]
    cdd=read(CDD/'完整测试与汇报/全部完成.json'); assert cdd['完整测试对数']==2200 and cdd['核验']=='PASS'
    result={'状态':'PASS','LOL原始485对全部保留且未跨训练验证':True,'LOL训练':459,'LOL留出验证':26,'LOL固定测试':15,'重复GT原文件实际解码复核':'三组全部像素一致','移动清单':repair['移动清单'],'所有任务跨训练验证测试GT重复':0,'前三任务训练清单保持原样':True,'正式测试总数':1930,'CDD完成记录保持有效':cdd,'时间':time.strftime('%Y-%m-%d %H:%M:%S %z')}
    atomic_json(CONTROL/'真实数据划分修复核验.json',result); print('真实分组、原始数据全集、固定测试集和配置清单SHA核验：PASS',flush=True)
if __name__=='__main__': main()
