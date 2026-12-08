"""下载固定官方版本，校验LFS SHA和ZIP CRC，中文解压并按清晰场景划分。"""
from CDD11实验公共 import *
import concurrent.futures, shutil, zlib, zipfile
import requests

def download(entry):
    name=entry['path']; dest=BASE/'官方压缩包'/('训练集.zip' if name=='train.zip' else '测试集.zip')
    dest.parent.mkdir(parents=True,exist_ok=True)
    expected=entry['lfs']['oid']; total=entry['size']; proof=dest.with_suffix('.校验.json')
    if dest.exists() and proof.exists() and read(proof).get('SHA256')==expected and dest.stat().st_size==total:
        return dest
    for attempt in range(15):
        check_pause()
        pos=dest.stat().st_size if dest.exists() else 0
        if pos==total: break
        if pos>total: raise ValueError('压缩包大于官方长度，拒绝覆盖')
        try:
            u=f'{URL}/resolve/{REV}/{name}?download=true&恢复位置={pos}'
            with requests.get(u,headers={'Range':f'bytes={pos}-'} if pos else {},stream=True,timeout=(20,45)) as r:
                r.raise_for_status()
                if pos and (r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {pos}-')):
                    raise ValueError('服务器未正确支持续传，保留原文件等待重试')
                with dest.open('ab') as f:
                    began=time.monotonic(); last=began; start=pos
                    for b in r.iter_content(1024*1024):
                        check_pause()
                        if not b: continue
                        f.write(b); pos+=len(b)
                        if pos>total: raise ValueError('服务端返回长度越界')
                        if time.monotonic()-last>=5:
                            atomic_json(CONTROL/(dest.stem+'下载进度.json'),{'已下载字节':pos,'总字节':total,'每秒字节':(pos-start)/max(1,time.monotonic()-began),'更新时间':time.time()})
                            last=time.monotonic()
                    f.flush(); os.fsync(f.fileno())
            if pos==total: break
        except (requests.RequestException,ValueError) as e:
            print(name,'下载重试',attempt+1,type(e).__name__,str(e)[:160],flush=True)
            if attempt==14: raise
            time.sleep(min(20,attempt+2))
    if dest.stat().st_size!=total: raise ValueError('下载长度不符')
    got=sha(dest)
    if got!=expected: raise ValueError('官方压缩包SHA不一致：'+name)
    atomic_json(proof,{'SHA256':got,'官方LFS_SHA256':expected,'字节':total,'固定版本':REV})
    print('官方压缩包SHA通过',dest,flush=True)
    return dest

def extract(dest, split):
    root=DATA/split; marker=root/'完整解压核验.json'
    if marker.exists(): return
    root.mkdir(parents=True,exist_ok=True)
    count=0
    with zipfile.ZipFile(dest) as z:
        records=[]
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith('.png'): continue
            check_pause()
            parts=Path(info.filename).parts
            if '..' in parts or len(parts)<3: raise ValueError('异常ZIP路径')
            group=parts[-2]
            if group not in CN: raise ValueError('未知图像分组：'+group)
            target=root/CN[group]/parts[-1]; target.parent.mkdir(parents=True,exist_ok=True)
            okay=target.exists() and target.stat().st_size==info.file_size
            if okay:
                okay=(zlib.crc32(target.read_bytes())&0xffffffff)==info.CRC
            if not okay: atomic_bytes(target,z.read(info))  # ZipFile.read也校验CRC
            count+=1
            records.append({'文件':str(target),'字节':info.file_size,'ZIP_CRC32':info.CRC,'原ZIP路径':info.filename})
            if count%100==0: status('解压与CRC核验',划分=split,已完成文件=count)
        write_csv(root/'官方文件索引.csv',records)
    atomic_json(marker,{'状态':'PASS','图像文件数':count,'原包SHA256':sha(dest),'固定版本':REV})

def build():
    import numpy as np
    from PIL import Image
    index={}; groups={}
    for split in ('训练','测试'):
        root=DATA/split; names=sorted(p.name for p in (root/'清晰图').glob('*.png'))
        expected=1183 if split=='训练' else 200
        if len(names)!=expected: raise ValueError(f'{split}清晰场景数应为{expected}，实为{len(names)}')
        for g in COMBOS:
            if set(p.name for p in (root/CN[g]).glob('*.png'))!=set(names): raise ValueError('11类配对不完整')
        hashes={}
        for i,n in enumerate(names):
            check_pause()
            with Image.open(root/'清晰图'/n) as im:
                im=im.convert('RGB'); size=im.size
                h=hashlib.sha256(str(size).encode()+im.tobytes()).hexdigest()
            hashes[n]=h
            for g in COMBOS:
                with Image.open(root/CN[g]/n) as im:
                    im.verify()
                with Image.open(root/CN[g]/n) as im:
                    if im.size!=size: raise ValueError('输入GT尺寸不符')
            if i%20==0: status('场景与11类配对核验',划分=split,已核验场景=i+1,目标=expected)
        index[split]=hashes; groups[split]=names
    from collections import Counter,defaultdict
    counts=Counter(index['训练'].values())
    duplicate_groups=defaultdict(list)
    for name,h in index['训练'].items(): duplicate_groups[h].append(name)
    duplicates=[v for v in duplicate_groups.values() if len(v)>1]
    if len(set(index['测试'].values()))!=200: raise ValueError('测试集存在GT重复，需要单独说明有效场景数')
    if set(index['训练'].values())&set(index['测试'].values()): raise ValueError('官方训练测试存在GT像素重复')
    # 官方训练集存在4组同像素GT的不同编号；重复组全部保留在训练，不拆到验证。
    # 验证从GT像素只出现一次的编号中随机留出60个，11类退化随编号一起留出。
    singleton=[n for n in groups['训练'] if counts[index['训练'][n]]==1]
    held=set(np.random.default_rng(20261018).choice(singleton,60,replace=False).tolist())
    train_hashes={h for n,h in index['训练'].items() if n not in held}
    val_hashes={index['训练'][n] for n in held}
    if train_hashes&val_hashes: raise ValueError('训练验证GT像素组交叉')
    def row(split,g,n): return {'任务':CN[g],'清晰场景':n,'GT像素SHA256':index[split][n],
        '退化图':str(DATA/split/CN[g]/n),'清晰图':str(DATA/split/'清晰图'/n)}
    train={CN[g]:[row('训练',g,n) for n in groups['训练'] if n not in held] for g in COMBOS}
    val=[row('训练',g,n) for g in COMBOS for n in sorted(held)]
    test=[row('测试',g,n) for g in COMBOS for n in groups['测试']]
    # 训练期间固定每类4场景中心128验证；完整660对留出集仍保存，正式测试200场景×11类。
    sampled=sorted(held)[:4]
    mini=[r for r in val if r['清晰场景'] in sampled]
    manifest={'版本':1,'来源':URL,'固定版本':REV,'训练':train,'验证':mini,'完整留出验证':val,'测试':test,
              '划分说明':'官方1183训练编号含4组重复GT；重复组全留训练，在单例GT组中固定种子留出60；训练1123编号含1119种唯一GT，测试官方200；各编号11种退化同属一组',
              '训练重复GT分组':duplicates,'训练GT像素唯一数量':len(train_hashes),'验证GT像素唯一数量':len(val_hashes),
              '场景像素重复核验':'PASS','训练对数':sum(map(len,train.values())),'测试对数':len(test)}
    cfg={'实验编号':EXP,'启用提示层':[1,2,3],'数据清单':str(MANIFEST),'随机种子':42,'图块':128,'批大小':1,'线程':8,
         '学习率':2e-4,'最低学习率':1e-6,'预热步数':500,'总训练步数':manifest['训练对数']*3,
         '保存间隔':100,'验证间隔':1123,'验证裁剪':128,'初始化':'随机初始化，完整官方PromptIR；不载入ABC或官方预训练权重',
         '范围说明':'CDD11全部11类，1123训练编号（1119种GT像素）各三次遍历；4组重复GT全留训练，60单例GT留出，200官方测试场景；单种子CPU有限预算基础实验，非论文收敛复现'}
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    if MANIFEST.exists() and read(MANIFEST)!=manifest: raise ValueError('已有清单不同，拒绝覆盖')
    if CFG.exists() and read(CFG)!=cfg: raise ValueError('已有配置不同，拒绝覆盖')
    atomic_json(MANIFEST,manifest); atomic_json(CFG,cfg)
    atomic_json(MANIFEST.parent/'数据完整性核验.json',{'状态':'PASS','官方训练编号':1183,'官方训练GT像素唯一数':len(set(index['训练'].values())),
       '训练编号':1123,'训练GT像素唯一数':len(train_hashes),'重复GT分组':duplicates,'重复组处理':'同组全部保留在训练，验证仅从单例组抽取',
       '留出场景':60,'测试场景':200,
       '退化类数':11,'训练对数':12353,'验证对数':660,'训练期间小验证对数':44,'正式测试对数':2200,'跨组GT像素重复':0,'配置SHA256':sha(CFG),'清单SHA256':sha(MANIFEST)})
    status('数据准备完成',训练对数=12353,正式测试对数=2200,训练步数=37059)

def main():
    BASE.mkdir(parents=True,exist_ok=True); CONTROL.mkdir(parents=True,exist_ok=True)
    if (MANIFEST.parent/'数据完整性核验.json').exists():
        proof=read(MANIFEST.parent/'数据完整性核验.json')
        if proof['配置SHA256']!=sha(CFG) or proof['清单SHA256']!=sha(MANIFEST): raise ValueError('冻结清单/配置改变')
        return
    status('核对官方固定版本')
    r=requests.get(f'{URL.replace("https://huggingface.co/datasets/","https://huggingface.co/api/datasets/")}/tree/{REV}',timeout=40); r.raise_for_status()
    entries=[e for e in r.json() if e['path'] in ('train.zip','test.zip')]
    if len(entries)!=2: raise ValueError('官方数据包缺失')
    atomic_json(BASE/'官方来源与文件身份.json',{'来源':URL,'版本':REV,'文件':entries})
    remaining=sum(max(0,e['size']-((BASE/'官方压缩包'/('训练集.zip' if e['path']=='train.zip' else '测试集.zip')).stat().st_size if (BASE/'官方压缩包'/('训练集.zip' if e['path']=='train.zip' else '测试集.zip')).exists() else 0)) for e in entries)
    if shutil.disk_usage(BASE).free<remaining+60*1024**3: raise OSError('磁盘余量不足以完成数据和完整输出，保留已有文件')
    status('下载官方训练及测试压缩包',总下载字节=sum(e['size'] for e in entries))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: files=list(pool.map(download,entries))
    for entry,path in zip(entries,files): extract(path,'训练' if entry['path']=='train.zip' else '测试')
    build()

if __name__=='__main__': main()
