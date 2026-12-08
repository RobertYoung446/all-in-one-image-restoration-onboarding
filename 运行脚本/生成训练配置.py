"""生成实际数据清单及 CPU 短程/云端训练配置，拒绝缺数据的假实验。"""
from pathlib import Path
import json
from 公共工具 import ROOT, DATA, dump, read_rgb, sha256

COMBOS=['低光','雾','雨','雪','低光加雾','低光加雨','低光加雪','雾加雨','雾加雪','低光加雾加雨','低光加雾加雪']


def paired(folder, task, limit=None):
    rows=[]
    for inp in sorted(p for p in (folder/'退化图').glob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp'}):
        if task=='去雨' and not inp.name.lower().startswith('rain-'):
            continue
        gt=folder/'清晰图'/inp.name
        if not gt.exists() and task=='去雨':
            gt=gt.with_name(inp.name.replace('rain-','norain-'))
        if not gt.exists() and task=='去雾':
            gt=gt.with_name(inp.name.split('_')[0]+'.png')
        if not gt.exists():raise ValueError(f'缺GT:{inp}')
        rows.append({'任务':task,'退化图':str(inp),'清晰图':str(gt)})
    return rows[:limit] if limit else rows


def denoise(folder, limit=None):
    paths=sorted(p for p in folder.rglob('*') if p.suffix.lower() in {'.png','.jpg','.bmp','.jpeg'})
    if limit:paths=paths[:limit]
    return [{'任务':'去噪','退化图':None,'清晰图':str(p),'噪声':25} for p in paths]


def interleave(groups):
    n=max(len(g) for g in groups)
    return [groups[k][i%len(groups[k])] for i in range(n) for k in range(len(groups))]


def cdd(split):
    base=DATA/'CDD-11小样本'/split
    groups=[]
    for task in COMBOS:
        rows=[{'任务':task,'退化图':str(p),'清晰图':str(base/'清晰图'/p.name)}
              for p in sorted((base/task).glob('*.png'))]
        groups.append(rows)
    if any(not g for g in groups):raise ValueError('CDD-11某类缺失')
    return interleave(groups)


def save_manifest(name, train, test, scope):
    if not train or not test:raise ValueError('训练或测试为空')
    gt_train={sha256(r['清晰图']) for r in train}
    gt_test={sha256(r['清晰图']) for r in test}
    if gt_train & gt_test:raise ValueError('训练/测试清晰图完全相同，存在泄漏')
    for r in train+test:
        gt=read_rgb(r['清晰图'])
        if r.get('退化图') and read_rgb(r['退化图']).shape!=gt.shape:
            raise ValueError(f'配对图像尺寸不一致:{r}')
    path=ROOT/'05_实验结果/配置'/f'{name}_数据清单.json'
    dump(path,{'范围':scope,'训练':train,'测试':test,'训练测试GT哈希检查':'PASS'})
    return str(path.relative_to(ROOT)).replace('\\','/')


def config(exp, manifest, prompts, steps, scope):
    dump(ROOT/'05_实验结果/配置'/f'{exp}.json',{
        '实验编号':exp,'数据清单':manifest,'启用提示层':prompts,'随机种子':42,
        '图块':32,'测试裁剪':64,'批大小':1,'学习率':0.0002,'训练步数':steps,
        '线程':4,'初始化':'随机初始化，完整官方PromptIR','范围说明':scope})


if __name__=='__main__':
    dn=denoise(DATA/'去噪/训练/BSD400',8)
    rain=paired(DATA/'去雨/训练','去雨',8)
    haze=paired(DATA/'去雾/训练','去雾',8)
    haze_test=paired(DATA/'去雾/测试','去雾',2)
    if not haze or not haze_test:
        raise RuntimeError('RESIDE训练或测试尚未准备。等待真实数据，不以CDD-11替代标准三任务。')
    test=denoise(DATA/'去噪/测试/CBSD68',2)+paired(DATA/'去雨/测试','去雨',2)+haze_test
    scope='完整官方网络，BSD400/RainTrainL/混合RESIDE真实小样本，32×32图块、短程训练；未恢复训练图的OTS/ITS原始标识，非论文完整训练'
    manifest=save_manifest('三任务短程',interleave([dn,rain,haze]),test,scope)
    for exp,prompts in [('A_全部提示',[1,2,3]),('B_仅深层提示',[3]),('C_仅浅层提示',[1])]:
        config(exp,manifest,prompts,30,scope+'；未启用提示置零，交互及降维层保留')
    low=paired(DATA/'低光/训练','低光增强',2)
    low_test=paired(DATA/'低光/测试','低光增强',1)
    blur=paired(DATA/'去模糊小样本/训练','去模糊',2)
    blur_test=paired(DATA/'去模糊小样本/测试','去模糊',1)
    if low and low_test and blur and blur_test:
        fs='五任务真实数据小样本：BSD400、RainTrainL、RESIDE、GoPro、LOL；非完整五任务基准'
        fm=save_manifest('五任务短程',interleave([dn,rain,haze,blur,low]),test+blur_test+low_test,fs)
        config('五任务_短程验证',fm,[1,2,3],30,fs)
    else:
        print('五任务待补齐LOL数据，不伪造完成状态',flush=True)
    cm=save_manifest('CDD11短程',cdd('训练'),cdd('测试'),'官方CDD-11：每类训练2个场景、测试1个场景；11类均覆盖')
    config('CDD11_十一类混合退化验证',cm,[1,2,3],33,'官方CDD-11小样本、单模型覆盖11类；非完整基准评价')
    print('配置与数据检查完成',flush=True)
