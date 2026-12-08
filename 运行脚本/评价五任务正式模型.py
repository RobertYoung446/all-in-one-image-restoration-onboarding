"""原始五任务最终模型的完整评价；逐图原子提交，可暂停续测。"""
from 五任务实验公共 import *
import argparse, collections, html, math, shutil, sys, zipfile
_dll=[]
if os.name=='nt':
    folder=Path(sys.prefix)/'Library/bin'
    os.environ['PATH']=str(folder)+os.pathsep+os.environ.get('PATH','')
    _dll.append(os.add_dll_directory(str(folder)))
import numpy as np, torch
from PIL import Image
from 公共工具 import make_model,read_rgb,tensor,array,metrics,save_comparison

def audit_training(cfg,manifest):
    from 正式分段训练 import BalancedSampler,learning_rate
    rows=csv_rows(TRAIN_OUT/'训练日志.csv'); total=cfg['总训练步数']
    if [int(r['步数']) for r in rows]!=list(range(1,total+1)): raise ValueError('训练步数未连续完成')
    sampler=BalancedSampler(manifest['训练'],cfg['随机种子'],cfg['批大小']); counts=collections.Counter()
    for i,r in enumerate(rows):
        t,indices,sigma=sampler.at(i)
        if r['任务']!=t or r['训练索引']!=';'.join(map(str,indices)): raise ValueError('训练采样与冻结规则不一致')
        if not math.isfinite(float(r['L1损失'])) or abs(float(r['学习率'])-learning_rate(cfg,i+1))>1e-15: raise ValueError('损失或学习率异常')
        for index in indices: counts[(t,index)]+=1
    coverage={t:sum(counts[(t,i)]>0 for i in range(len(group))) for t,group in manifest['训练'].items()}
    if coverage!={t:len(group) for t,group in manifest['训练'].items()}: raise ValueError('训练数据没有全部覆盖')
    steps=list(range(cfg['验证间隔'],total+1,cfg['验证间隔']))
    for step in steps:
        p=TRAIN_OUT/f'独立验证_步数{step:06d}'
        v=csv_rows(p/'逐图指标.csv'); groups=collections.defaultdict(list)
        if len(v)!=len(manifest['验证']): raise ValueError('小验证数量异常')
        for r in v: groups[r['任务']].append(float(r['复原PSNR']))
        if set(groups)!=set(TASKS): raise ValueError('小验证任务缺失')
        if abs(float(np.mean([np.mean(a) for a in groups.values()]))-read(p/'验证说明.json')['按任务平均PSNR'])>1e-8: raise ValueError('小验证均值异常')
    return {'状态':'PASS','训练步数':total,'日志连续且采样学习率逐步一致':True,'五任务覆盖':coverage,'独立验证轮数':len(steps)}

def encode_png(a):
    b=io.BytesIO(); Image.fromarray(a).save(b,format='PNG'); return b.getvalue()
def encode_npy(a):
    b=io.BytesIO(); np.save(b,a,allow_pickle=False); return b.getvalue()

def evaluate(smoke=False):
    cfg=read(CFG); manifest=read(MANIFEST); proof=read(MANIFEST.parent/'数据完整性核验.json')
    if sha(CFG)!=proof['配置SHA256'] or sha(MANIFEST)!=proof['清单SHA256']: raise ValueError('数据身份改变')
    root=BASE/'整图启动检查' if smoke else OUT; root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['线程']); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    source=WEIGHTS/'最新断点.pth'; state=torch.load(source,map_location='cpu',weights_only=True)
    identity=state['身份校验']
    expected={'配置SHA256':sha(CFG),'数据清单SHA256':sha(MANIFEST),'训练脚本SHA256':sha(ROOT/'运行脚本/正式分段训练.py'),'公共工具SHA256':sha(ROOT/'运行脚本/公共工具.py'),'官方模型SHA256':sha(ROOT/'04_PromptIR实验/官方源码/net/model.py')}
    if identity!=expected: raise ValueError('权重、配置、清单、源码不匹配')
    step=state['global_step']
    if not smoke and step!=cfg['总训练步数']: raise ValueError('训练预算尚未完成')
    if not all(torch.isfinite(t).all() for t in state['state_dict'].values()): raise ValueError('模型存在非有限数')
    for opt in state['optimizer_state']['state'].values():
        for t in opt.values():
            if torch.is_tensor(t) and not torch.isfinite(t).all(): raise ValueError('优化器存在非有限数')
        if int(opt['step'])!=step: raise ValueError('优化器步数不符')
    model=make_model([1,2,3],cfg['随机种子']); model.load_state_dict(state['state_dict'],strict=True); model.eval(); del state
    if not smoke: atomic_json(root/'训练完成核验.json',audit_training(cfg,manifest))
    ident={**expected,'最终权重SHA256':sha(source),'模型步数':step,'评价脚本SHA256':sha(__file__),'五任务公共SHA256':sha(ROOT/'运行脚本/五任务实验公共.py'),'仅启动检查':smoke,
       '协议':'完整图中心裁为16倍数，不缩放不分块；RGB float32 clamp，skimage PSNR/SSIM data_range1、SSIM均匀7窗；三任务复用原冻结精确输入，GoPro标准blur，LOLv1镜像；最终权重不按测试选取',
       '环境':{'Python':sys.version,'Torch':str(torch.__version__),'NumPy':np.__version__,'线程':cfg['线程']}}
    ident['实验身份SHA256']=hashlib.sha256(json.dumps(ident,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    if (root/'实验身份.json').exists() and read(root/'实验身份.json')!=ident: raise ValueError('已有评价身份不同，拒绝混写')
    atomic_json(root/'实验身份.json',ident)
    rows=manifest['测试']
    if smoke: rows=[next(r for r in rows if r['任务']==t) for t in TASKS]
    result=[]; files=[]
    for i,row in enumerate(rows,1):
        check_pause(); group=row['评价组']; directory=root/'逐图结果'/group/row['清晰场景']; commit=directory/'完成记录.json'
        if commit.exists():
            record=read(commit)
            if record['实验身份SHA256']!=ident['实验身份SHA256'] or record['样本']!=row: raise ValueError('逐图身份异常')
            for artifact in record['文件']:
                if sha(directory/artifact['文件名'])!=artifact['SHA256']: raise ValueError('结果文件SHA不符')
            if sha(row['退化图'])!=record['源输入SHA256'] or sha(row['清晰图'])!=record['源GTSHA256']: raise ValueError('评价输入或GT改变')
        else:
            began=time.monotonic(); gt=read_rgb(row['清晰图']); inp=read_rgb(row['退化图'])
            if gt.shape!=inp.shape: raise ValueError('输入与GT尺寸不符')
            h,w=gt.shape[:2]; hh,ww=h-h%16,w-w%16; top,left=(h-hh)//2,(w-ww)//2
            gt=gt[top:top+hh,left:left+ww]; inp=inp[top:top+hh,left:left+ww]
            with torch.inference_mode(): pred=array(model(tensor(inp)))
            if not np.isfinite(pred).all(): raise ValueError('模型输出非有限数')
            truth=gt.astype(np.float32)/255; degraded=inp.astype(np.float32)/255; before=metrics(degraded,truth); after=metrics(pred,truth)
            measured={'序号':i,'任务':row['任务'],'评价组':group,'清晰场景':row['清晰场景'],'评价高':hh,'评价宽':ww,'输入PSNR':before['PSNR'],'输入SSIM':before['SSIM'],'复原PSNR':after['PSNR'],'复原SSIM':after['SSIM'],'耗时秒':time.monotonic()-began}
            if not all(math.isfinite(measured[k]) for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM')): raise ValueError('指标非有限')
            artifacts={'退化输入.png':encode_png(inp),'清晰目标.png':encode_png(gt),'模型复原.png':encode_png((pred*255).clip(0,255).astype(np.uint8)),'模型复原_float32.npy':encode_npy(pred)}
            saved=[]
            for name,data in artifacts.items():
                atomic_bytes(directory/name,data); saved.append({'文件名':name,'字节':len(data),'SHA256':hashlib.sha256(data).hexdigest()})
            record={'实验身份SHA256':ident['实验身份SHA256'],'样本':row,'指标':measured,'源输入SHA256':sha(row['退化图']),'源GTSHA256':sha(row['清晰图']),'文件':saved}
            atomic_json(commit,record)
        result.append(record['指标'])
        for item in record['文件']: files.append({'文件':str(directory/item['文件名']),**item})
        if sum(r['评价组']==group for r in result)<=2:
            with Image.open(directory/'退化输入.png') as im: a=np.asarray(im).astype(np.float32)/255
            with Image.open(directory/'清晰目标.png') as im: g=np.asarray(im).astype(np.float32)/255
            p=np.load(directory/'模型复原_float32.npy',allow_pickle=False)
            save_comparison(root/'汇报对比图'/f'{group}_{row["清晰场景"]}.png',a,p,g,f'{group} PSNR {record["指标"]["复原PSNR"]:.3f}')
        write_csv(root/'逐图指标.csv',result); status('整图启动检查' if smoke else '五任务正式完整评价',已完成=i,目标=len(rows),评价组=group)
        if i%10==0 or smoke: print('五任务整图评价',i,'/',len(rows),group,flush=True)
    ids=[(r['评价组'],r['清晰场景']) for r in result]
    if len(set(ids))!=len(rows) or [r['序号'] for r in result]!=list(range(1,len(rows)+1)): raise ValueError('测试样本重复或缺失')
    counts=collections.Counter(r['评价组'] for r in result)
    if not smoke and dict(counts)!=manifest['测试评价组数量']: raise ValueError('测试评价组计数不符')
    summaries=[]
    for group in counts:
        rs=[r for r in result if r['评价组']==group]
        summaries.append({'评价组':group,'样本数':len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM')}})
    persisted=csv_rows(root/'逐图指标.csv')
    if len(persisted)!=len(result): raise ValueError('磁盘CSV数量异常')
    for a,b in zip(persisted,result):
        for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM'):
            if float(a[k])!=b[k]: raise ValueError('磁盘与完成记录指标不一致')
    write_csv(root/'汇总指标.csv',summaries); write_csv(root/'文件校验索引.csv',files)
    for i,item in enumerate(files,1):
        check_pause()
        if sha(item['文件'])!=item['SHA256']: raise ValueError('最终结果文件SHA异常')
        if i%100==0: status('五任务结果最终SHA核验',已完成=i,目标=len(files))
    atomic_json(root/'完整评价核验.json',{'状态':'PASS','实际评价数':len(rows),'仅启动检查':smoke,'评价组数量':dict(counts),'文件SHA重算通过':True,'磁盘CSV核验':'PASS','模型步数':step,'实验身份SHA256':ident['实验身份SHA256']})
    if not smoke: report(root,summaries,ident,cfg,manifest)

def report(root,rows,ident,cfg,manifest):
    title='原始PromptIR五任务基础实验：完整测试与汇报'
    text=[f"完整官方网络和全部三层提示，从零训练{cfg['总训练步数']}步；五项任务均衡轮转，训练清单全部覆盖。",
      '去噪在三个噪声等级分别评价，去雨、去雾、去模糊、低光各自汇报。去噪三个噪声等级仍属于同一任务；不将不同任务简单混合成一个论文成绩。',
      '前三任务复用已核验的官方协议精确输入和GT；整图中心裁为16倍数，不缩放不分块。指标按未量化float32计算，PNG仅作展示。',
      manifest['划分说明'],cfg['范围说明'],
      'GoPro为作者发布完整数据；LOLv1为第三方公开镜像，固定版本与SHA不等于证明和作者包字节一致。前三任务原数据来源和规模限制沿用冻结清单。',
      '128图块、batch1、单种子CPU有限预算基线。完成预算不等于充分收敛；此五任务扩展不属于原PromptIR三任务论文成绩复现。']
    headers=['评价组','样本数','输入PSNR','复原PSNR','输入SSIM','复原SSIM']; cells=[[r[k] if k in ('评价组','样本数') else f'{r[k]:.6f}' for k in headers] for r in rows]
    table='\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in cells]])
    atomic_bytes(root/'汇报说明.md',('# '+title+'\n\n'+'\n\n'.join(text)+'\n\n'+table+'\n').encode('utf-8'))
    import matplotlib
    matplotlib.use('Agg'); from matplotlib import pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']; plt.rcParams['axes.unicode_minus']=False
    logs=csv_rows(TRAIN_OUT/'训练日志.csv'); fig,ax=plt.subplots(figsize=(11,4))
    bins=[logs[i:i+100] for i in range(0,len(logs),100)]
    ax.plot([int(b[-1]['步数']) for b in bins],[np.mean([float(r['L1损失']) for r in b]) for b in bins]); ax.set_xlabel('训练步数'); ax.set_ylabel('每100步平均L1'); fig.tight_layout(); fig.savefig(root/'训练损失曲线.png',dpi=150); plt.close(fig)
    vals=sorted([read(p) for p in TRAIN_OUT.glob('独立验证_步数*/验证说明.json')],key=lambda r:r['步数']); fig,ax=plt.subplots(figsize=(11,4)); ax.plot([r['步数'] for r in vals],[r['按任务平均PSNR'] for r in vals]); ax.set_xlabel('训练步数'); ax.set_ylabel('128中心裁剪五任务平均PSNR'); fig.tight_layout(); fig.savefig(root/'独立小验证曲线.png',dpi=150); plt.close(fig)
    figs=['训练损失曲线.png','独立小验证曲线.png']+[p.relative_to(root).as_posix() for p in sorted((root/'汇报对比图').glob('*.png'))]
    body='<html lang="zh-CN"><meta charset="utf-8"><style>body{font:17px/1.7 Microsoft YaHei;max-width:1200px;margin:35px auto}img{max-width:100%}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}</style><h1>'+title+'</h1>'
    body+=''.join('<p>'+html.escape(t)+'</p>' for t in text)+'<table><tr>'+''.join('<th>'+k+'</th>' for k in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in cells)+'</table>'+''.join('<p><img src="'+f+'"></p>' for f in figs)+'</html>'
    atomic_bytes(root/'汇报说明.html',body.encode('utf-8'))
    snapshots=root/'源码与配置快照'; snapshots.mkdir(exist_ok=True)
    paths=[CFG,MANIFEST,MANIFEST.parent/'数据完整性核验.json',MANIFEST.parent/'低光重复GT分组修复.json',BASE/'数据来源与固定版本.json',TRAIN_OUT/'训练日志.csv',TRAIN_OUT/'身份校验.json',ROOT/'04_PromptIR实验/官方源码/net/model.py',ROOT/'05_实验结果/配置/正式三任务_数据清单.json']
    paths+=list((BASE/'固定版本压缩包').glob('*.核验.json'))
    paths += [ROOT/'运行脚本'/n for n in ['五任务实验公共.py','准备五任务正式数据.py','低光重复分组.py','五任务错误信息.py','评价五任务正式模型.py','执行五任务基础实验.py','正式分段训练.py','公共工具.py','手动训练入口.py','安全续训入口.py']]
    for p in paths: shutil.copy2(p,snapshots/p.name)
    atomic_json(root/'权重来源.json',{'路径':str(WEIGHTS/'最新断点.pth'),'SHA256':ident['最终权重SHA256'],'训练步数':cfg['总训练步数'],'初始化':'从零seed42'})
    archive=root/'五任务基础实验汇报材料.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in root.rglob('*'):
            if p.is_file() and '逐图结果' not in p.parts and p.suffix!='.zip': z.write(p,p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip(): raise ValueError('汇报ZIP CRC异常')
    atomic_json(root/'全部完成.json',{'状态':'全部完成','训练步数':cfg['总训练步数'],'完整测试对数':len(manifest['测试']),'核验':'PASS','资料包CRC':'PASS','完成时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})
    atomic_bytes(ROOT/'06_实验报告/五任务基础实验_完成结果.md',('# 五任务基础实验完成结果\n\n'+table+'\n\n[完整图文汇报](F:/图像复原实验资源/五任务基础实验/完整测试与汇报/汇报说明.html)\n').encode('utf-8'))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--启动检查',action='store_true')
    try: evaluate(p.parse_args().启动检查)
    except PauseRequested: print('评价结果已按图保存，可从完成记录继续。',flush=True)
