"""固定版本下载GoPro与LOLv1，配对/CRC核验和独立划分，生成原始模型配置。"""
from 五任务实验公共 import *
import collections, concurrent.futures, random, shutil, zipfile, zlib
import requests
from 低光重复分组 import close_holdout_groups
SOURCES=[
 {'数据':'GoPro','库':'snah/GOPRO_Large','版本':'592978466ae510d2734b199cad2fc79a346bda1c','文件':'GOPRO_Large.zip','本地':'去模糊完整集.zip','字节':9540471600,'SHA256':'24532c036712515cf33803704421311c91f6a080e76049d7e5e7fd22389f128e','来源性质':'作者项目页面直接链接的作者HF发布'},
 {'数据':'LOL训练','库':'okita-souji/LOLv1','版本':'443818c380a4159db7f344cd9319b75e85ee5cbf','文件':'train.zip','本地':'低光训练集.zip','字节':336008302,'SHA256':'0ec5aa80d9f78e47cfb6141dcbc0d01e3bd781e52873c9d6a083e9f34e99dce5','来源性质':'第三方公开LOLv1镜像，未证明与作者Google Drive字节完全一致'},
 {'数据':'LOL测试','库':'okita-souji/LOLv1','版本':'443818c380a4159db7f344cd9319b75e85ee5cbf','文件':'test.zip','本地':'低光测试集.zip','字节':10959599,'SHA256':'d425ccb38436d2fd4b26783b0ff97b6fc14a34524c1924a7dc62e9c0d9c9f080','来源性质':'第三方公开LOLv1镜像，保留来源限制'}]

def download(e):
    if e['数据']=='GoPro':
        from GoPro下载互斥 import archive_lock
        with archive_lock(wait=True,check=check_pause): return download_unlocked(e)
    return download_unlocked(e)

def download_unlocked(e):
    path=BASE/'固定版本压缩包'/e['本地']; path.parent.mkdir(parents=True,exist_ok=True)
    proof=path.with_suffix('.核验.json')
    if proof.exists() and path.exists() and path.stat().st_size==e['字节'] and read(proof).get('SHA256')==e['SHA256']: return path
    for attempt in range(20):
        check_pause(); pos=path.stat().st_size if path.exists() else 0
        if pos==e['字节']: break
        if pos>e['字节']: raise ValueError('下载文件越界，保留现有文件')
        try:
            url=f"https://huggingface.co/datasets/{e['库']}/resolve/{e['版本']}/{e['文件']}?download=true&offset={pos}"
            with requests.get(url,headers={'Range':f'bytes={pos}-'} if pos else {},stream=True,timeout=(20,40)) as r:
                r.raise_for_status()
                if pos and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {pos}-')): raise ValueError('服务器未按请求续传，禁止拼接')
                start=pos; began=last=time.monotonic()
                with path.open('ab') as f:
                    for b in r.iter_content(1024*1024):
                        check_pause()
                        if not b: continue
                        if pos+len(b)>e['字节']: raise ValueError('下载超出固定长度')
                        f.write(b); pos+=len(b)
                        if time.monotonic()-last>=3:
                            atomic_json(CONTROL/(e['数据']+'下载进度.json'),{'已下载字节':pos,'总字节':e['字节'],'每秒字节':(pos-start)/max(1,time.monotonic()-began),'更新时间':time.time()}); last=time.monotonic()
                    f.flush(); os.fsync(f.fileno())
            if pos==e['字节']: break
        except (requests.RequestException,ValueError) as exc:
            print(e['数据'],'下载重试',attempt+1,str(exc)[:140],flush=True)
            if attempt==19: raise
            time.sleep(min(20,attempt+2))
    if path.stat().st_size!=e['字节'] or sha(path)!=e['SHA256']: raise ValueError('压缩包固定SHA或长度不符：'+e['数据'])
    atomic_json(proof,{'状态':'PASS',**e}); print('下载与SHA通过',e['数据'],flush=True)
    return path

def mapping(e,name):
    parts=Path(name).parts; lower=[s.lower() for s in parts]
    if '..' in parts or Path(name).is_absolute(): raise ValueError('ZIP路径越界')
    if not name.lower().endswith(('.png','.jpg','.jpeg','.bmp')) or '__MACOSX' in parts: return None
    if e['数据']=='GoPro':
        # 标准blur版本；不混入blur_gamma或all中间帧。序列保留在中文目录下，原序列名写入文件名。
        split='训练' if 'train' in lower else '测试' if 'test' in lower else None
        kind='清晰图' if 'sharp' in lower else '退化图' if 'blur' in lower else None
        if not split or not kind: return None
        gi=lower.index('sharp' if kind=='清晰图' else 'blur'); sequence=parts[gi-1]
        return DATA/'去模糊'/split/kind/(sequence+'__'+parts[-1])
    split='训练' if e['数据']=='LOL训练' else '测试'
    kind='清晰图' if any(p in ('high','target','gt','normal') for p in lower[:-1]) else '退化图' if any(p in ('low','input') for p in lower[:-1]) else None
    if kind is None: raise ValueError('未知LOL配对目录：'+name)
    return DATA/'低光'/split/kind/parts[-1]

def extract(e,path):
    proof=BASE/'数据清单与核验'/(e['数据']+'解压核验.json')
    if proof.exists(): return
    records=[]; seen=set()
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir(): continue
            dest=mapping(e,info.filename)
            if dest is None: continue
            check_pause()
            if dest in seen: raise ValueError('ZIP映射后重名：'+str(dest))
            seen.add(dest)
            if not dest.exists() or dest.stat().st_size!=info.file_size or zlib.crc32(dest.read_bytes())&0xffffffff!=info.CRC: atomic_bytes(dest,z.read(info))
            records.append({'原包路径':info.filename,'本地文件':str(dest),'字节':info.file_size,'CRC32':info.CRC})
            if len(records)%100==0: status('中文解压与CRC核验',数据=e['数据'],已完成=len(records))
    if not records: raise ValueError('未识别任何配对图像')
    write_csv(proof.with_suffix('.csv'),records); atomic_json(proof,{'状态':'PASS','图像数':len(records),'原包SHA256':e['SHA256']})

def build():
    # 仅用单线程逐图读取，避免与正在运行的CDD整图评价争抢内存。
    from PIL import Image
    prior_path=ROOT/'05_实验结果/配置/正式三任务_数据清单.json'; prior=read(prior_path)
    train=prior['训练']; val=list(prior['验证'])
    held_source=prior['独立留出全部']
    held=[r for rows in held_source.values() for r in rows] if isinstance(held_source,dict) else list(held_source)
    def pairs(task,folder,split):
        a=DATA/folder/split/'清晰图'; b=DATA/folder/split/'退化图'
        names=sorted(p.name for p in a.glob('*') if p.is_file())
        if not names or set(names)!=set(p.name for p in b.glob('*') if p.is_file()): raise ValueError('完整配对缺失：'+task+split)
        return [{'任务':task,'清晰图':str(a/n),'退化图':str(b/n),'序列组':n.split('__')[0] if '__' in n else Path(n).stem} for n in names]
    blur=pairs('去模糊','去模糊','训练'); bt=pairs('去模糊','去模糊','测试')
    low=pairs('低光增强','低光','训练'); lt=pairs('低光增强','低光','测试')
    if (len(blur),len(bt),len(low),len(lt))!=(2103,1111,485,15): raise ValueError(f'完整数据规模不符：{len(blur)},{len(bt)},{len(low)},{len(lt)}')
    rng=random.Random(20261020)
    # 一个原始录制编号的所有子序列一并留出，避免相邻帧在训练和验证间拆分。
    recordings=sorted({r['序列组'].split('_')[0] for r in blur}); group=rng.choice(recordings)
    bv=[r for r in blur if r['序列组'].split('_')[0]==group]; train['去模糊']=[r for r in blur if r not in bv]
    lv=[low[i] for i in sorted(rng.sample(range(len(low)),20))]; train['低光增强']=[r for r in low if r not in lv]
    val+=bv[::max(1,len(bv)//4)][:4]+lv[:4]; held+=bv+lv
    # 三任务测试直接复用此前官方协议生成并完成SHA登记的精确输入/GT；噪声无需重新随机生成。
    frozen=read(BASELINE/'冻结测试清单.json'); baseline_id=read(BASELINE/'实验身份.json')['实验身份SHA256']
    complete=read(BASELINE/'完成核验.json')
    if complete['样本数']!=804 or complete['状态']!='完整评价已完成': raise ValueError('三任务参考输入未完整冻结')
    test=[]
    for r in frozen['样本']:
        check_pause(); directory=BASELINE/'逐图结果'/r['组别']/r['样本标识']; rec=read(directory/'完成记录.json')
        if rec['实验身份SHA256']!=baseline_id or rec['样本']!=r: raise ValueError('参考输入身份不符')
        for name in ['退化输入.png','清晰目标.png']:
            key=str((directory/name).relative_to(BASELINE)); evidence=rec['保存文件'][key]
            if sha(directory/name)!=evidence['SHA256']: raise ValueError('参考输入或GT改变')
        test.append({'任务':r['任务'],'评价组':r['组别'],'清晰场景':r['样本标识'],'清晰图':str(directory/'清晰目标.png'),'退化图':str(directory/'退化输入.png'),'原始清晰图':r['GT原文件'],'噪声':r['σ'],'参考实验身份':baseline_id})
    for r in bt+lt: test.append({**r,'评价组':r['任务'],'清晰场景':Path(r['清晰图']).stem})
    cache={}; audit=[]; sets={k:set() for k in ['训练','验证','测试']}
    def info(path):
        if path not in cache:
            check_pause()
            with Image.open(path) as im:
                rgb=im.convert('RGB'); rgb.load(); size=rgb.size; pixel=hashlib.sha256(str(size).encode()+rgb.tobytes()).hexdigest()
            if min(size)<128: raise ValueError('图像不足128：'+path)
            cache[path]=(size,pixel)
        return cache[path]
    for split,rows in [('训练',[r for rows in train.values() for r in rows]),('验证',held+val),('测试',test)]:
        for i,r in enumerate(rows):
            size,h=info(r.get('原始清晰图',r['清晰图'])); sets[split].add(h)
            gt_size=info(r['清晰图'])[0]
            if r.get('退化图'):
                with Image.open(r['退化图']) as im:
                    im.verify()
                with Image.open(r['退化图']) as im:
                    if im.size!=gt_size: raise ValueError('配对尺寸不符：'+str(r))
            r['GT像素SHA256']=h
            if i%100==0: status('完整配对和跨集合像素核验',划分=split,已完成=i+1,目标=len(rows))
        audit.append({'划分':split,'记录数':len(rows),'GT像素唯一数':len(sets[split])})
    before_intersections={a+'与'+b:len(sets[a]&sets[b]) for a,b in [('训练','验证'),('训练','测试'),('验证','测试')]}
    # LOLv1含同一正常曝光GT对应多个低光输入的组。初选验证图后保留整个GT组。
    low_held=[r for r in held if r['任务']=='低光增强']
    train['低光增强'],low_held,moved=close_holdout_groups(train['低光增强'],low_held)
    held+=moved
    audit=[]
    for split,rows in [('训练',[r for group_rows in train.values() for r in group_rows]),('验证',held+val),('测试',test)]:
        sets[split]={r['GT像素SHA256'] for r in rows}
        audit.append({'划分':split,'记录数':len(rows),'GT像素唯一数':len(sets[split])})
    intersections={a+'与'+b:len(sets[a]&sets[b]) for a,b in [('训练','验证'),('训练','测试'),('验证','测试')]}
    repair={'状态':'PASS' if not any(intersections.values()) else '仍有冲突','修复前跨集合重复':before_intersections,'修复后跨集合重复':intersections,'策略':'固定种子初选20对后，将相同GT像素组全部留在验证侧；原文件与测试集不变','原低光训练对数':len(train['低光增强'])+len(moved),'修复后低光训练对数':len(train['低光增强']),'低光留出验证对数':len(low_held),'从训练移入留出的配对数':len(moved),'移动清单':moved}
    atomic_json(MANIFEST.parent/'低光重复GT分组修复.json',repair)
    diagnostic=MANIFEST.parent/'跨集合重复诊断.json'
    if diagnostic.exists() and not any(intersections.values()):
        old=read(diagnostic); old.update({'当前处理状态':'已按GT像素完整分组修复','修复记录':str(MANIFEST.parent/'低光重复GT分组修复.json')}); atomic_json(diagnostic,old)
    if any(intersections.values()):
        groups={}
        for split,rows in [('训练',[r for rows in train.values() for r in rows]),('验证',held+val),('测试',test)]:
            for r in rows:
                h=r['GT像素SHA256']
                if any(h in sets[a]&sets[b] for a,b in [('训练','验证'),('训练','测试'),('验证','测试')]):
                    group=groups.setdefault(h,{'训练':[],'验证':[],'测试':[]})
                    if r not in group[split]: group[split].append(r)
        atomic_json(MANIFEST.parent/'跨集合重复诊断.json',{'状态':'发现冲突','跨集合重复':intersections,'重复组':groups})
        raise ValueError('GT像素跨集合重复：'+str(intersections))
    total=max(map(len,train.values()))*5
    manifest={'版本':2,'训练':train,'验证':val,'完整留出验证':held,'测试':test,'来源':SOURCES,'三任务清单SHA256':sha(prior_path),
       'GoPro留出录制编号':group,'低光留出验证对数':len(low_held),'低光重复分组修复':repair,'划分说明':f'GoPro按原录制编号留出所有子序列；LOL固定种子初选20对后按相同GT完整分组，共留出{len(low_held)}对、训练{len(train["低光增强"])}对；前三任务沿用已有独立划分。像素排重不能证明所有语义场景独立。',
       '范围限制':prior.get('限制'),'三任务测试输入':'使用已核验的官方协议精确输入及GT，不使用参考模型的复原图',
       '训练数量':{t:len(v) for t,v in train.items()},'测试评价组数量':dict(collections.Counter(r['评价组'] for r in test))}
    cfg={'实验编号':EXP,'启用提示层':[1,2,3],'数据清单':str(MANIFEST),'随机种子':42,'图块':128,'批大小':1,'线程':8,'学习率':2e-4,'最低学习率':1e-6,'预热步数':500,'总训练步数':total,'保存间隔':100,'验证间隔':1000,'验证裁剪':128,'初始化':'随机初始化完整官方PromptIR；不载入ABC、CDD或发布权重','范围说明':'本机CPU单种子有限预算五任务基础实验。任务均衡轮转，最大任务清单完整遍历一次；不等于充分收敛或论文训练预算。GoPro作者数据；LOLv1第三方镜像；去雾原混合6000对来源限制沿用三任务清单。'}
    for path,obj in [(MANIFEST,manifest),(CFG,cfg)]:
        if path.exists() and read(path)!=obj: raise ValueError('冻结配置或清单不同，拒绝覆盖')
        atomic_json(path,obj)
    atomic_json(MANIFEST.parent/'数据完整性核验.json',{'状态':'PASS','统计':audit,'跨集合GT像素重复':intersections,'GoPro原训练':2103,'GoPro原测试':1111,'LOL原训练':485,'LOL原测试':15,'LOL正式训练':len(train['低光增强']),'LOL留出验证':len(low_held),'LOL重复组修复移出训练对数':len(moved),'正式训练数量':manifest['训练数量'],'正式测试对数':len(test),'评价组数量':manifest['测试评价组数量'],'验证对数':len(val),'GoPro留出录制编号':group,'GoPro留出对数':len(bv),'总训练步数':total,'配置SHA256':sha(CFG),'清单SHA256':sha(MANIFEST)})
    status('五任务数据与配置准备完成',训练步数=total,测试对数=len(test)); print('五任务数据核验PASS',len(test),'次测试，训练预算',total,flush=True)

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    proof=MANIFEST.parent/'数据完整性核验.json'
    if proof.exists():
        p=read(proof)
        if p['配置SHA256']!=sha(CFG) or p['清单SHA256']!=sha(MANIFEST): raise ValueError('冻结文件身份改变')
        return
    if shutil.disk_usage(BASE).free<70*1024**3: raise OSError('F盘不足70GiB安全余量，保留已有文件')
    atomic_json(BASE/'数据来源与固定版本.json',{'文件':SOURCES,'GoPro作者页面':'https://seungjunnah.github.io/Datasets/gopro','LOL作者页面':'https://daooshee.github.io/BMVC2018website/','说明':'GoPro使用作者页面直接链接HF包；LOL为第三方镜像，不能称作者包字节复核通过。'})
    status('下载完整GoPro与LOLv1固定版本')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: paths=list(pool.map(download,SOURCES))
    for e,p in zip(SOURCES,paths): extract(e,p)
    build()
if __name__=='__main__':
    try: main()
    except PauseRequested: print('数据准备已保存暂停，可从当前下载位置继续。',flush=True)
    except Exception as exc:
        detail={'进程PID':os.getpid(),'开始Unix时间':PROCESS_START,'入口':Path(__file__).name,'错误类型':type(exc).__name__,'原因':str(exc),'建议':'按GT像素相同的图像组修正数据划分，保持训练、验证、测试互不重叠后继续' if '跨集合重复' in str(exc) else '查看错误日志及数据核验记录，处理后点击开始 / 继续','日志':str(CONTROL/'批次运行输出.log'),'更新时间':time.strftime('%Y-%m-%d %H:%M:%S %z')}
        atomic_json(CONTROL/'阶段错误详情.json',detail); status('数据准备失败',错误原因=str(exc)); raise
