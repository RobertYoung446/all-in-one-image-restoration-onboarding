"""固定最终权重，官方200场景×11类整图评价，可在图像边界暂停续测。"""
from CDD11实验公共 import *
import argparse, collections, io, math, shutil, sys, zipfile
_dll=[]
if os.name=='nt':
    bin=Path(sys.prefix)/'Library/bin'; os.environ['PATH']=str(bin)+os.pathsep+os.environ.get('PATH',''); _dll.append(os.add_dll_directory(str(bin)))
import numpy as np, torch
from PIL import Image
from 公共工具 import make_model,read_rgb,tensor,array,metrics,save_comparison

def png(arr):
    b=io.BytesIO(); Image.fromarray(arr).save(b,format='PNG'); return b.getvalue()

def npy(arr):
    b=io.BytesIO(); np.save(b,arr,allow_pickle=False); return b.getvalue()

def digest_json(obj): return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def audit_training(cfg):
    rows=csv_rows(TRAIN_OUT/'训练日志.csv'); total=cfg['总训练步数']
    if [int(r['步数']) for r in rows]!=list(range(1,total+1)): raise ValueError('训练日志步数不连续或未完成')
    counts=collections.Counter()
    for r in rows:
        if not math.isfinite(float(r['L1损失'])): raise ValueError('训练损失异常')
        for index in r['训练索引'].split(';'): counts[(r['任务'],int(index))]+=1
    for g in COMBOS:
        for i in range(1123):
            if counts[(CN[g],i)]!=3: raise ValueError('训练采样未完整覆盖三遍')
    vals=list(TRAIN_OUT.glob('独立验证_步数*/验证说明.json'))
    if len(vals)!=total//cfg['验证间隔']: raise ValueError('周期验证次数不完整')
    for p in vals:
        v=csv_rows(p.parent/'逐图指标.csv')
        if len(v)!=44: raise ValueError('验证数量异常')
        tasks=collections.defaultdict(list)
        for r in v: tasks[r['任务']].append(float(r['复原PSNR']))
        if len(tasks)!=11 or any(len(x)!=4 for x in tasks.values()): raise ValueError('验证任务不全')
        mean=float(np.mean([np.mean(v) for v in tasks.values()]))
        if abs(mean-read(p)['按任务平均PSNR'])>1e-8: raise ValueError('验证均值异常')
    return {'状态':'PASS','实际训练步数':total,'连续日志条数':len(rows),'每退化类完整遍历次数':3,'独立小验证轮数':len(vals)}

def evaluate(limit=0, smoke=False):
    cfg=read(CFG); manifest=read(MANIFEST); source=WEIGHTS/'最新断点.pth'
    train_gt={r['GT像素SHA256'] for group in manifest['训练'].values() for r in group}
    val_gt={r['GT像素SHA256'] for r in manifest['完整留出验证']}
    test_gt={r['GT像素SHA256'] for r in manifest['测试']}
    if (len(train_gt),len(val_gt),len(test_gt))!=(1119,60,200): raise ValueError('GT像素唯一数量与冻结分组不符')
    if train_gt&val_gt or train_gt&test_gt or val_gt&test_gt: raise ValueError('训练验证测试GT像素组交叉')
    root=BASE/'整图启动检查' if smoke else OUT
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    state=torch.load(source,map_location='cpu',weights_only=True)
    if not smoke and state['global_step']!=cfg['总训练步数']: raise ValueError('正式评价要求训练预算完成')
    if state['身份校验']['配置SHA256']!=sha(CFG) or state['身份校验']['数据清单SHA256']!=sha(MANIFEST): raise ValueError('训练身份与数据不匹配')
    for name,relative in [('训练脚本SHA256','正式分段训练.py'),('公共工具SHA256','公共工具.py')]:
        if state['身份校验'][name]!=sha(ROOT/'运行脚本'/relative): raise ValueError('冻结训练源码改变')
    if state['身份校验']['官方模型SHA256']!=sha(ROOT/'04_PromptIR实验/官方源码/net/model.py'): raise ValueError('模型源码改变')
    if not all(torch.isfinite(t).all() for t in state['state_dict'].values()): raise ValueError('模型有非有限权重')
    model=make_model([1,2,3],cfg['随机种子']); model.load_state_dict(state['state_dict'],strict=True); model.eval()
    if not smoke:
        for opt in state['optimizer_state']['state'].values():
            for t in opt.values():
                if torch.is_tensor(t) and not torch.isfinite(t).all(): raise ValueError('优化器非有限')
            if int(opt['step'])!=cfg['总训练步数']: raise ValueError('优化器步数不符')
        audit=audit_training(cfg); atomic_json(root/'训练完成核验.json',audit)
    step=int(state['global_step']); del state
    protocol={'模型':'完整官方PromptIR，全部提示[1,2,3]，随机初始化后CDD11训练',
              '权重选取':'最终预算权重，不按测试分数挑选','裁剪':'中心裁为16倍数；不缩放、不分块',
              '指标':'RGB float32 [0,1]，输出clamp；skimage PSNR/SSIM data_range=1，SSIM均匀7窗channel_axis=-1',
              '输入':'官方CDD11现成退化，不重新合成','测试':'官方200清晰场景×11类退化；场景间独立，11类共享GT',
              '范围':'本机CPU有限预算基础实验，非论文训练预算或收敛复现','启动检查':smoke}
    ident={'配置SHA256':sha(CFG),'清单SHA256':sha(MANIFEST),'权重SHA256':sha(source),'权重步数':step,
           '评价脚本SHA256':sha(__file__),'实验公共工具SHA256':sha(ROOT/'运行脚本/CDD11实验公共.py'),
           '公共工具SHA256':sha(ROOT/'运行脚本/公共工具.py'),'官方模型SHA256':sha(ROOT/'04_PromptIR实验/官方源码/net/model.py'),'协议':protocol}
    ident['实验身份SHA256']=digest_json(ident)
    ip=root/'实验身份.json'
    if ip.exists() and read(ip)!=ident: raise ValueError('已有测试身份不同，拒绝混用')
    atomic_json(ip,ident); atomic_json(root/'实际配置.json',cfg)
    rows=manifest['测试']
    if smoke:
        rows=[next(r for r in rows if r['任务']==CN[g]) for g in COMBOS]
    elif limit: raise ValueError('正式评价不允许静默抽样')
    result=[]; file_index=[]; began=time.monotonic()
    for i,row in enumerate(rows,1):
        check_pause()
        directory=root/'逐图结果'/row['任务']/row['清晰场景'].removesuffix('.png')
        commit=directory/'完成记录.json'
        if commit.exists():
            record=read(commit)
            if record['实验身份SHA256']!=ident['实验身份SHA256'] or record['样本']!=row: raise ValueError('已有逐图身份异常')
            for item in record['文件']:
                if sha(directory/item['文件名'])!=item['SHA256']: raise ValueError('已保存结果SHA不符')
            if sha(row['退化图'])!=record['源输入SHA256'] or sha(row['清晰图'])!=record['源GTSHA256']: raise ValueError('已保存样本源图改变')
        else:
            t=time.monotonic(); gt=read_rgb(row['清晰图']); inp=read_rgb(row['退化图'])
            if gt.shape!=inp.shape: raise ValueError('输入GT形状不同')
            h,w=gt.shape[:2]; hh,ww=h-h%16,w-w%16; top,left=(h-hh)//2,(w-ww)//2
            gt=gt[top:top+hh,left:left+ww]; inp=inp[top:top+hh,left:left+ww]
            with torch.inference_mode(): pred=array(model(tensor(inp)))
            if not np.isfinite(pred).all(): raise ValueError('非有限模型输出')
            before=metrics(inp.astype(np.float32)/255,gt.astype(np.float32)/255); after=metrics(pred,gt.astype(np.float32)/255)
            measured={'序号':i,'退化类型':row['任务'],'清晰场景':row['清晰场景'],'评价高':hh,'评价宽':ww,
                      '输入PSNR':before['PSNR'],'输入SSIM':before['SSIM'],'复原PSNR':after['PSNR'],'复原SSIM':after['SSIM'],'耗时秒':time.monotonic()-t}
            if not all(math.isfinite(measured[k]) for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM')): raise ValueError('指标非有限')
            artifacts={'退化输入.png':png(inp),'清晰目标.png':png(gt),'模型复原.png':png(np.clip(pred*255,0,255).astype(np.uint8)),'模型复原_float32.npy':npy(pred)}
            saved=[]
            for name,data in artifacts.items():
                atomic_bytes(directory/name,data); saved.append({'文件名':name,'字节':len(data),'SHA256':hashlib.sha256(data).hexdigest()})
            record={'实验身份SHA256':ident['实验身份SHA256'],'样本':row,'指标':measured,'源输入SHA256':sha(row['退化图']),'源GTSHA256':sha(row['清晰图']),'文件':saved}
            atomic_json(commit,record)
            if sum(r['退化类型']==row['任务'] for r in result)<2:
                save_comparison(root/'汇报对比图'/f'{row["任务"]}_{row["清晰场景"]}',inp.astype(np.float32)/255,pred,gt.astype(np.float32)/255,
                                f'{row["任务"]} PSNR {after["PSNR"]:.3f} SSIM {after["SSIM"]:.4f}')
        result.append(record['指标'])
        for item in record['文件']: file_index.append({'文件':str(directory/item['文件名']),**item})
        write_csv(root/'逐图指标.csv',result)
        status('整图启动检查' if smoke else '正式整图测试',已完成=i,目标=len(rows),退化类型=row['任务'],本次耗时秒=time.monotonic()-began)
        if i%10==0 or smoke: print('整图评价',i,'/',len(rows),row['任务'],flush=True)
    expected_ids=[(r['任务'],r['清晰场景']) for r in rows]
    if [(r['退化类型'],r['清晰场景']) for r in result]!=expected_ids or len(set(expected_ids))!=len(rows):
        raise ValueError('测试顺序或样本唯一性异常')
    if [r['序号'] for r in result]!=list(range(1,len(rows)+1)): raise ValueError('测试序号不连续')
    persisted=csv_rows(root/'逐图指标.csv')
    if len(persisted)!=len(result): raise ValueError('磁盘CSV数量异常')
    for saved,current in zip(persisted,result):
        for field in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM'):
            if float(saved[field])!=current[field]: raise ValueError('磁盘CSV与逐图记录指标不符')
    summaries=[]
    for g in COMBOS:
        group=[r for r in result if r['退化类型']==CN[g]]
        if len(group)!=(1 if smoke else 200): raise ValueError('退化类别数量不符')
        summaries.append({'退化类型':CN[g],'样本数':len(group),**{k:float(np.mean([r[k] for r in group])) for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM')}})
    write_csv(root/'汇总指标.csv',summaries); write_csv(root/'文件校验索引.csv',file_index)
    # 完成前重新从磁盘逐一核验所有原始保存文件，不能只依赖内存中的哈希。
    for i,item in enumerate(file_index,1):
        check_pause()
        if sha(item['文件'])!=item['SHA256']: raise ValueError('最终文件SHA核验失败')
        if i%100==0: status('最终文件SHA核验',已核验文件=i,目标=len(file_index))
    atomic_json(root/'完整评价核验.json',{'状态':'PASS','实际评价数':len(result),'目标':11 if smoke else 2200,'每类数量':1 if smoke else 200,
        '独立测试场景':1 if smoke else 200,'逐图序号连续且样本唯一':True,'磁盘CSV与逐图记录一致':True,
        '文件SHA重新计算通过':True,'文件数':len(file_index),'实验身份SHA256':ident['实验身份SHA256'],'模型步数':step,'仅启动检查':smoke})
    if not smoke: report(root,summaries,ident)

def report(root,rows,ident):
    import html
    title='原始PromptIR：CDD-11基础实验完整测试'
    paragraphs=['原始完整网络、全部三层提示，从零初始化；1123个训练样本编号（1119种GT像素）×11种退化，完整遍历三次，共37059步。',
      '官方1183个训练编号含4组重复GT（1179种GT像素）；重复组全部留在训练，固定种子从单例GT组留出60个验证场景，所有退化随清晰场景划分。训练期间固定4个留出场景×11类做128中心裁剪小验证。正式测试为官方200个无GT像素重复场景×11类，共2200次。',
      '完整测试中心裁为16的倍数，不缩放、不分块；RGB float32指标。33轮小验证和完整测试口径不同，不能混为一个分数。',
      '单随机种子、128图块、batch1、CPU有限预算基础实验，不能宣称充分收敛或严格复现原论文训练预算。',
      '11类测试共享200个清晰场景，不能写成2200个独立场景。ZIP包含汇报和核验证据，不包含全部原始浮点数组。']
    macro={k:float(np.mean([r[k] for r in rows])) for k in ('输入PSNR','输入SSIM','复原PSNR','复原SSIM')}
    paragraphs.append(f"11类等权平均：复原PSNR {macro['复原PSNR']:.4f} dB、SSIM {macro['复原SSIM']:.6f}；"
                      f"输入PSNR {macro['输入PSNR']:.4f} dB、SSIM {macro['输入SSIM']:.6f}。每类样本数相同，此均值也等于2200次逐图平均。")
    improved=sum(r['复原PSNR']>r['输入PSNR'] for r in rows)
    ssim_improved=sum(r['复原SSIM']>r['输入SSIM'] for r in rows)
    hardest=min(rows,key=lambda r:r['复原PSNR'])
    paragraphs.append(f"{improved}/11类的平均PSNR高于退化输入，{ssim_improved}/11类的平均SSIM高于输入；"
                      f"本次平均复原PSNR最低的类别为{hardest['退化类型']}（{hardest['复原PSNR']:.4f} dB）。"
                      '这些是当前基础模型的描述性结果，不构成与其他论文方法的公平排名。')
    headers=['退化类型','样本数','输入PSNR','复原PSNR','PSNR提高','输入SSIM','复原SSIM']
    cells=[[r['退化类型'],r['样本数'],f"{r['输入PSNR']:.4f}",f"{r['复原PSNR']:.4f}",f"{r['复原PSNR']-r['输入PSNR']:+.4f}",f"{r['输入SSIM']:.6f}",f"{r['复原SSIM']:.6f}"] for r in rows]
    table='\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in cells]])
    atomic_bytes(root/'汇报说明.md',('# '+title+'\n\n'+'\n\n'.join(paragraphs)+'\n\n'+table+'\n').encode('utf-8'))
    import matplotlib
    matplotlib.use('Agg'); from matplotlib import pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']; plt.rcParams['axes.unicode_minus']=False
    log=csv_rows(TRAIN_OUT/'训练日志.csv'); fig,ax=plt.subplots(figsize=(12,5))
    ax.plot([int(r['步数']) for r in log],[float(r['L1损失']) for r in log],alpha=.25,linewidth=.5)
    bins=[log[i:i+110] for i in range(0,len(log),110)]
    ax.plot([int(b[-1]['步数']) for b in bins],[np.mean([float(r['L1损失']) for r in b]) for b in bins],label='每110步平均L1')
    ax.set_xlabel('训练步数'); ax.set_ylabel('L1损失'); ax.legend(); fig.tight_layout(); fig.savefig(root/'训练损失曲线.png',dpi=150); plt.close(fig)
    curve=sorted([{'步数':read(p)['步数'],'PSNR':read(p)['按任务平均PSNR']} for p in TRAIN_OUT.glob('独立验证_步数*/验证说明.json')],key=lambda x:x['步数'])
    write_csv(root/'独立小验证曲线.csv',curve); fig,ax=plt.subplots(figsize=(12,5)); ax.plot([r['步数'] for r in curve],[r['PSNR'] for r in curve]); ax.set_xlabel('训练步数'); ax.set_ylabel('128中心裁剪小验证：11类等权PSNR'); fig.tight_layout(); fig.savefig(root/'独立小验证曲线.png',dpi=150); plt.close(fig)
    figs=['训练损失曲线.png','独立小验证曲线.png']+[p.relative_to(root).as_posix() for p in sorted((root/'汇报对比图').glob('*.png'))]
    body='<html lang="zh-CN"><meta charset="utf-8"><style>body{font:17px/1.7 Microsoft YaHei;margin:32px auto;max-width:1250px;padding:20px}table{border-collapse:collapse}td,th{padding:10px;border:1px solid #ccc}img{max-width:100%}</style><h1>'+title+'</h1>'
    body+=''.join('<p>'+html.escape(p)+'</p>' for p in paragraphs)+'<table><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr>'
    body+=''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in cells)+'</table>'
    body+=''.join('<p><img src="'+f+'"></p>' for f in figs)+'</html>'; atomic_bytes(root/'汇报说明.html',body.encode('utf-8'))
    snapshots=root/'源码与配置快照'; snapshots.mkdir(exist_ok=True)
    for path in [CFG,MANIFEST,MANIFEST.parent/'数据完整性核验.json',BASE/'官方来源与文件身份.json',
                 TRAIN_OUT/'身份校验.json',TRAIN_OUT/'训练日志.csv',
                 ROOT/'运行脚本/正式分段训练.py',ROOT/'运行脚本/公共工具.py',Path(__file__),
                 ROOT/'运行脚本/CDD11实验公共.py',ROOT/'运行脚本/手动训练入口.py',ROOT/'运行脚本/安全续训入口.py',
                 ROOT/'运行脚本/准备CDD十一类正式数据.py',ROOT/'运行脚本/执行CDD十一类基础实验.py',
                 ROOT/'04_PromptIR实验/官方源码/net/model.py']:
        shutil.copy2(path,snapshots/path.name)
    atomic_json(root/'权重来源.json',{'权重路径':str(WEIGHTS/'最新断点.pth'),'权重SHA256':ident['权重SHA256'],'初始化':'从零，seed42','训练步数':37059})
    with zipfile.ZipFile(root/'CDD十一类基础实验汇报材料.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob('*'):
            if path.is_file() and '逐图结果' not in path.parts and path.suffix!='.zip': z.write(path,path.relative_to(root).as_posix())
    with zipfile.ZipFile(root/'CDD十一类基础实验汇报材料.zip') as z:
        if z.testzip() is not None: raise ValueError('汇报资料包CRC异常')
    done_doc=ROOT/'06_实验报告/CDD十一类基础实验_完成结果.md'
    summary=('# CDD十一类基础实验完成结果\n\n完成时间：'+time.strftime('%Y-%m-%d %H:%M:%S %z')+
      '。**37059步训练、2200次完整测试、文件SHA核验及资料包CRC均已通过。**\n\n'+
      '\n\n'.join(paragraphs)+'\n\n'+table+'\n\n'+
      '[完整图文汇报](E:/图像复原实验资源/CDD十一类基础实验/完整测试与汇报/汇报说明.html)；'+
      '[汇报资料包](E:/图像复原实验资源/CDD十一类基础实验/完整测试与汇报/CDD十一类基础实验汇报材料.zip)。\n')
    atomic_bytes(done_doc,summary.encode('utf-8'))
    atomic_json(root/'全部完成.json',{'状态':'全部完成','训练步数':37059,'完整测试对数':2200,'每类':200,'核验':'PASS','资料包CRC':'PASS','完成时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--启动检查',action='store_true'); args=p.parse_args(); evaluate(smoke=args.启动检查)
