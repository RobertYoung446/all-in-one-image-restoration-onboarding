"""读取冻结实验结果，生成离线综合报告与高清科研图；不修改实验结果。"""
from pathlib import Path
import csv, json, hashlib, shutil, html, zipfile, statistics, collections, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'06_实验报告/2026年10月25日_综合实验汇报'
FIG=OUT/'高清图表'; DATA=OUT/'数据与证据'; IMG=OUT/'复原图对比'
for d in (OUT,FIG,DATA,IMG): d.mkdir(parents=True,exist_ok=True)
ABC=Path('E:/图像复原实验资源/本机两万步模型测试/2026年10月18日_ABC提示层消融汇报')
CDD=Path('E:/图像复原实验资源/CDD十一类基础实验/完整测试与汇报')
FIVE=Path('F:/图像复原实验资源/五任务基础实验/完整测试与汇报')
COLORS=['#167c80','#5268bc','#d18b32']; INK='#173044'; GREY='#9babb7'; RED='#bd5048'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac7cf','axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path'})
sources=[]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
 return h.hexdigest()
def register(p,label):
 p=Path(p); dest=DATA/(label+'_'+p.name)
 if not any(s['原文件']==str(p) for s in sources):
  shutil.copy2(p,dest); sources.append({'原文件':str(p),'报告内快照':str(dest.relative_to(OUT)),'SHA256':sha(p)})
def readj(p,label=None):
 if label: register(p,label)
 return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def readcsv(p,label=None):
 if label: register(p,label)
 with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def writecsv(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def jsonout(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def short(g): return g.replace('去噪_','去噪 ').replace('去雨_Rain100L','Rain100L').replace('去雾_SOTS户外','SOTS 户外')
def finish(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=200,bbox_inches='tight',facecolor='white')
 fig.savefig(FIG/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)
 return name
abcproof=readj(ABC/'完成核验.json','ABC'); assert abcproof['状态']=='PASS'
abc_summary=readcsv(ABC/'ABC完整测试指标.csv','ABC')
roots={k:Path(v) for k,v in abcproof['结果目录'].items()}
roots.update({'CDD':CDD,'五任务':FIVE})
allrows=[]; by={}; checks=[]
for exp,root in roots.items():
 raw=readcsv(root/'逐图指标.csv',exp);rows=[]
 for r in raw:
  g=r.get('组别',r.get('评价组',r.get('退化类型'))); scene=r.get('样本标识',r.get('清晰场景'))
  row={'实验':exp,'评价组':g,'样本':scene,**{k:float(r[k]) for k in ['输入PSNR','输入SSIM','复原PSNR','复原SSIM']}}
  row['PSNR提升']=row['复原PSNR']-row['输入PSNR'];row['SSIM提升']=row['复原SSIM']-row['输入SSIM']
  row['目录']=str(root/r['结果相对目录']) if '结果相对目录' in r else str(root/'逐图结果'/g/(Path(scene).stem if exp=='CDD' else scene))
  rows.append(row)
 expected=804 if exp in 'ABC' else (2200 if exp=='CDD' else 1930)
 assert len(rows)==expected and len({(r['评价组'],r['样本']) for r in rows})==expected
 assert all(np.isfinite([r[k] for k in ['输入PSNR','输入SSIM','复原PSNR','复原SSIM']]).all() for r in rows)
 by[exp]=rows;allrows+=rows
 for name in ['完整评价核验.json','完整测试核验.json','全部完成.json','完成核验.json','汇报完整性核验.json','实验身份.json','权重来源.json','模型来源.json']:
  if (root/name).exists(): readj(root/name,exp)
 if exp in ['CDD','五任务']:
  assert readj(root/'全部完成.json')['状态']=='全部完成'
  assert readj(root/'完整评价核验.json')['状态']=='PASS'
 checks.append({'实验':exp,'唯一逐图记录数':expected,'数值有限':True})
groups={e:list(dict.fromkeys(r['评价组'] for r in rows)) for e,rows in by.items()}
summary=[]
for exp,rows in by.items():
 for group in groups[exp]:
  rs=[r for r in rows if r['评价组']==group]
  summary.append({'实验':exp,'评价组':group,'样本数':len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in ['输入PSNR','复原PSNR','PSNR提升','输入SSIM','复原SSIM','SSIM提升']},'PSNR改善比例':sum(r['PSNR提升']>0 for r in rs)/len(rs)})
lookup={(r['实验'],r['评价组']):r for r in summary}
# 独立重算原汇总均值，防止图表引用错误口径。
for r in abc_summary:
 for k in ['PSNR','SSIM']:
  assert abs(float(r[k])-lookup[(r['模型组'],r['评价组'])]['复原'+k])<1e-9
for exp,root,gkey in [('CDD',CDD,'退化类型'),('五任务',FIVE,'评价组')]:
 for r in readcsv(root/'汇总指标.csv',exp):
  for k in ['输入PSNR','复原PSNR','输入SSIM','复原SSIM']:
   assert abs(float(r[k])-lookup[(exp,r[gkey])][k])<1e-9
writecsv(DATA/'综合指标汇总.csv',summary);writecsv(DATA/'全部逐图指标_6542次.csv',allrows)

# ABC受控消融：使用零点明确的差值图，原始值在完整表中提供。
gabc=groups['A'];fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
for ax,metric,fmt in zip(axes,['PSNR','SSIM'],['+.3f','+.4f']):
 for j,exp in enumerate(['B','C']):
  vals=[lookup[exp,g]['复原'+metric]-lookup['A',g]['复原'+metric] for g in gabc]
  y=np.arange(len(gabc))+(j-.5)*.28
  ax.barh(y,vals,height=.25,color=COLORS[j+1],label={'B':'B 仅深层','C':'C 仅浅层'}[exp])
  for yy,v in zip(y,vals): ax.annotate(format(v,fmt),(v,yy),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=10)
 ax.axvline(0,color=INK,lw=.9);ax.set_yticks(range(len(gabc)),[short(g) for g in gabc]);ax.invert_yaxis();ax.margins(x=.30)
 ax.set_xlabel('相对 A 的 '+metric+(' 差值 / dB' if metric=='PSNR' else ' 差值'));ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
finish(fig,'01_ABC提示层消融差值')

def dumbbell(exp,name):
 gs=groups[exp]; fig,axes=plt.subplots(1,2,figsize=(13,max(4.8,len(gs)*.43)),layout='constrained')
 for ax,metric in zip(axes,['PSNR','SSIM']):
  inp=[lookup[exp,g]['输入'+metric] for g in gs]; pred=[lookup[exp,g]['复原'+metric] for g in gs]; yy=np.arange(len(gs))
  ax.hlines(yy,inp,pred,color='#ced9e0',lw=5);ax.scatter(inp,yy,c=GREY,s=36,label='退化输入',zorder=3);ax.scatter(pred,yy,c=[COLORS[0] if b>=a else RED for a,b in zip(inp,pred)],s=45,label='模型复原',zorder=4)
  for y,a,b in zip(yy,inp,pred): ax.annotate(f'{b:.2f}' if metric=='PSNR' else f'{b:.3f}',(max(a,b),y),xytext=(7,0),textcoords='offset points',va='center',fontsize=10)
  ax.set_yticks(yy,[short(g) for g in gs]);ax.invert_yaxis();ax.set_xlabel(metric+(' / dB' if metric=='PSNR' else ''));ax.margins(x=.20);ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0,1.01),ncol=2);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 finish(fig,name)
dumbbell('CDD','02_CDD十一类输入与复原');dumbbell('五任务','03_五任务输入与复原')

# 相同804测试输入的描述性对照，逐样本检查输入指标一致。
amap={(r['评价组'],r['样本']):r for r in by['A']};paired=[]
for r in by['五任务']:
 key=(r['评价组'],r['样本'])
 if key in amap:
  a=amap[key]
  assert abs(a['输入PSNR']-r['输入PSNR'])<1e-9 and abs(a['输入SSIM']-r['输入SSIM'])<1e-9
  paired.append({'评价组':r['评价组'],'样本':r['样本'],'五任务减A_PSNR':r['复原PSNR']-a['复原PSNR'],'五任务减A_SSIM':r['复原SSIM']-a['复原SSIM']})
assert len(paired)==804;writecsv(DATA/'五任务与A共同测试逐图差值.csv',paired)
fig,ax=plt.subplots(figsize=(11,4.2),layout='constrained')
vals=[lookup['五任务',g]['复原PSNR']-lookup['A',g]['复原PSNR'] for g in gabc]
ax.barh([short(g) for g in gabc],vals,color=RED,height=.55);ax.axvline(0,color=INK,lw=1);ax.invert_yaxis();ax.set_xlim(min(vals)*1.3,.1);ax.set_xlabel('五任务模型减去三任务 A 的 PSNR / dB')
for y,v in enumerate(vals):ax.text(v-.035,y,f'{v:+.3f}',ha='right',va='center',weight='bold')
finish(fig,'04_五任务与三任务A共同测试对照')

blur=[r for r in by['五任务'] if r['评价组']=='去模糊'];delta=np.array([r['PSNR提升'] for r in blur]);neg=int((delta<0).sum())
seq=collections.defaultdict(list)
for r in blur: seq[r['样本'].split('__')[0]].append(r['PSNR提升'])
seqrows=[{'序列':k,'帧数':len(v),'平均PSNR提升':float(np.mean(v)),'PSNR下降帧数':sum(x<0 for x in v)} for k,v in sorted(seq.items())]
writecsv(DATA/'GoPro按序列诊断.csv',seqrows)
fig,axes=plt.subplots(1,2,figsize=(13,4.7),layout='constrained')
axes[0].hist(delta,bins=35,color=COLORS[0],edgecolor='white');axes[0].axvline(0,color=RED,lw=1.4,label='无改善');axes[0].axvline(delta.mean(),color=INK,ls='--',label=f'均值 {delta.mean():+.3f} dB');axes[0].set_xlabel('逐帧 PSNR 提升 / dB');axes[0].set_ylabel('测试帧数');axes[0].legend(frameon=False)
sv=sorted(seqrows,key=lambda r:r['平均PSNR提升']);axes[1].barh([r['序列'] for r in sv],[r['平均PSNR提升'] for r in sv],color=[COLORS[0] if r['平均PSNR提升']>=0 else RED for r in sv]);axes[1].axvline(0,color=INK,lw=.8);axes[1].tick_params(axis='y',labelsize=8);axes[1].set_xlabel('序列平均 PSNR 提升 / dB')
finish(fig,'05_GoPro逐帧与序列诊断')

# 训练历史只在相同验证口径内比较；不同任务组分面。
trainnames={'A':'正式训练_A_全部提示','B':'正式训练_B_仅深层提示','C':'正式训练_C_仅浅层提示','CDD':'CDD十一类_原始全部提示_从零基础训练','五任务':'五任务_原始全部提示_从零基础训练'}
trainstats=[]; curves={}; losses={}; budgets={'A':20000,'B':20000,'C':20000,'CDD':37059,'五任务':30000}
for exp,name in trainnames.items():
 p=ROOT/'05_实验结果/记录'/name;logs=readcsv(p/'训练日志.csv',exp+'_训练');assert [int(r['步数']) for r in logs]==list(range(1,budgets[exp]+1))
 vals=sorted([readj(f) for f in p.glob('独立验证_步数*/验证说明.json')],key=lambda r:r['步数']);curves[exp]=vals
 vrows=[{'步数':r['步数'],'按任务平均PSNR':r['按任务平均PSNR'],'图块':r['图块']} for r in vals];writecsv(DATA/(exp+'_独立小验证曲线.csv'),vrows)
 losses[exp]=[(int(logs[min(i+99,len(logs)-1)]['步数']),float(np.mean([float(r['L1损失']) for r in logs[i:i+100]]))) for i in range(0,len(logs),100)]
 tasks=collections.Counter(r['任务'] for r in logs)
 trainstats.append({'实验':exp,'训练步数':len(logs),'验证轮数':len(vals),'逐步记录耗时合计小时':sum(float(r['耗时秒']) for r in logs)/3600,'各任务更新次数':dict(tasks),'末次验证PSNR':vals[-1]['按任务平均PSNR'],'最后五次验证范围':[min(r['按任务平均PSNR'] for r in vals[-5:]),max(r['按任务平均PSNR'] for r in vals[-5:])]})
jsonout(DATA/'训练预算与验证统计.json',trainstats)
fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
for ax,es,title in zip(axes,[['A','B','C'],['CDD'],['五任务']],['ABC：同一三任务小验证','CDD：11类小验证','五任务：五任务小验证']):
 for j,e in enumerate(es):ax.plot([r['步数'] for r in curves[e]],[r['按任务平均PSNR'] for r in curves[e]],color=COLORS[j],label=e,lw=1.8)
 ax.set_title(title,fontsize=12);ax.set_xlabel('训练步数');ax.set_ylabel('128裁剪验证 PSNR / dB');ax.grid(alpha=.15);ax.legend(frameon=False)
finish(fig,'06_独立小验证训练轨迹')
fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
for ax,es,title in zip(axes,[['A','B','C'],['CDD'],['五任务']],['ABC','CDD-11','五任务']):
 for j,e in enumerate(es):ax.plot(*zip(*losses[e]),label=e,color=COLORS[j],lw=1.2)
 ax.set_title(title);ax.set_xlabel('训练步数');ax.set_ylabel('每100步平均 L1');ax.legend(frameon=False);ax.grid(alpha=.15)
finish(fig,'07_训练损失轨迹')

# 系统性样例选择：最接近PSNR提升中位数，另保留最差去模糊帧。
examples=[]; selection=[]
def example(exp,g,mode='median'):
 rs=[r for r in by[exp] if r['评价组']==g];mid=statistics.median(r['PSNR提升'] for r in rs)
 r=min(rs,key=lambda r:(abs(r['PSNR提升']-mid),r['样本'])) if mode=='median' else min(rs,key=lambda r:(r['PSNR提升'],r['样本']))
 tag=f'{exp}_{g}_{"中位提升样例" if mode=="median" else "最大退步样例"}';p=Path(r['目录']); copied=[]
 record=readj(p/'完成记录.json')
 for n in ['退化输入.png','模型复原.png','清晰目标.png']:
  a=p/n; dest=IMG/(tag+'_'+n);actual=sha(a)
  if '文件' in record: expected=next(f['SHA256'] for f in record['文件'] if f['文件名']==n)
  else: expected=next(v['SHA256'] for k,v in record['保存文件'].items() if Path(k).name==n)
  assert actual==expected;shutil.copy2(a,dest);copied.append(dest)
 fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained',gridspec_kw={'height_ratios':[2,1]})
 for j,(f,label) in enumerate(zip(copied,['退化输入','模型复原','清晰目标'])):
  with Image.open(f) as im: a=np.array(im.convert('RGB'))
  h,w=a.shape[:2];size=max(32,min(h,w)//3);top=(h-size)//2;left=(w-size)//2
  axes[0,j].imshow(a);axes[0,j].add_patch(plt.Rectangle((left,top),size,size,fill=False,ec='#efb23e',lw=1.2));axes[0,j].set_title(label,fontsize=12)
  axes[1,j].imshow(a[top:top+size,left:left+size]);axes[1,j].set_title('固定中心区域放大',fontsize=9)
  axes[0,j].axis('off');axes[1,j].axis('off')
 fig.suptitle(f'{exp} · {g} · ΔPSNR {r["PSNR提升"]:+.3f} dB',fontsize=14)
 out=IMG/(tag+'_对比.png');fig.savefig(out,dpi=170,bbox_inches='tight');plt.close(fig)
 obj={'实验':exp,'评价组':g,'样本':r['样本'],'选择规则':'PSNR提升最接近组内中位数' if mode=='median' else '组内PSNR提升最低','PSNR提升':r['PSNR提升'],'SSIM提升':r['SSIM提升'],'复原PSNR':r['复原PSNR'],'对比图':str(out.relative_to(OUT)).replace('\\','/'),'原目录':str(p),'图像SHA已核验':True,'输入图':str(copied[0].relative_to(OUT)).replace('\\','/'),'复原图':str(copied[1].relative_to(OUT)).replace('\\','/')}
 examples.append(obj);selection.append(obj)
for args in [('五任务','去模糊'),('五任务','去模糊','worst'),('五任务','低光增强'),('五任务','去雾_SOTS户外'),('CDD','低光'),('CDD','低光加雾加雪')]:example(*args)
# ABC使用原报告已经注明选择规则的同图对比，保留来源说明。
shutil.copy2(ABC/'低分样例_去雾_SOTS户外.png',IMG/'ABC去雾低分同图对比.png');register(ABC/'汇报说明.md','ABC说明')
jsonout(DATA/'样例选择与图像核验.json',selection)
jsonout(DATA/'原始资料来源与SHA256.json',sources)
jsonout(DATA/'汇总核验.json',{'状态':'PASS','实验检查':checks,'总评价次数':len(allrows),'已重算全部组均值':True,'共同测试输入指标逐图一致':len(paired),'选入报告的原图SHA核验':'PASS','说明':'本次重新核验指标及选入报告的图像，不重新推理，不重新计算全部原始数组的SHA。全量输出SHA通过依据各实验已保存核验记录。'})

def table(rows,cols):
 return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k,_ in cols)+'</tr>' for r in rows)+'</tbody></table></div>'
def chart(name,caption):return f'<figure><a href="高清图表/{name}.png" target="_blank"><img src="高清图表/{name}.svg" alt="{caption}" loading="lazy"></a><figcaption>{caption}　<a href="高清图表/{name}.png">高清 PNG</a> · <a href="高清图表/{name}.svg">矢量 SVG</a></figcaption></figure>'
def esc(t):return html.escape(str(t))
cddavg=np.mean([r['复原PSNR'] for r in by['CDD']]);gain=float(delta.mean());negative=neg/len(blur)*100
budgetrows=[{'实验':'A / B / C 提示消融','设置':'全部 / 仅深 / 仅浅','步数':'各 20,000','评价':'各 804，共 2,412','说明':'同一三任务清单，同预算同采样，最终权重'}, {'实验':'CDD-11 基础实验','设置':'全部三层提示','步数':'37,059','评价':'200场景 × 11类 = 2,200','说明':'11类共享场景，1123训练编号完整遍历3次'}, {'实验':'五任务基础实验','设置':'全部三层提示','步数':'30,000','评价':'7个评价组，共 1,930','说明':'五任务各6000次更新，从零训练'}]
matrix=table(budgetrows,[('实验','实验'),('设置','提示设置'),('步数','训练步数'),('评价','正式测试'),('说明','比较范围')])
gallery=''.join(f'<article class="sample" data-group="{esc(e["实验"])}"><h3>{esc(e["实验"])} · {esc(e["评价组"])}</h3><p class="muted">{esc(e["选择规则"])}，样本 {esc(e["样本"])}。ΔPSNR {e["PSNR提升"]:+.3f} dB，ΔSSIM {e["SSIM提升"]:+.4f}。</p><a href="{e["对比图"]}" target="_blank"><img src="{e["对比图"]}" alt="输入、复原、目标及中心放大对比" loading="lazy"></a><details><summary>拖动查看输入与复原</summary><div class="wipe"><img src="{e["输入图"]}" alt="退化输入"><img class="over" src="{e["复原图"]}" alt="模型复原"></div><label>左侧复原 / 右侧输入 <input type="range" min="0" max="100" value="50" aria-label="复原图覆盖比例"></label></details></article>' for e in examples)
css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf2f4;color:#173044;font:16px/1.75 "Microsoft YaHei",sans-serif}a{color:#167c80;text-underline-offset:4px}nav{position:sticky;top:0;background:#fffef8ee;backdrop-filter:blur(12px);z-index:9;border-bottom:1px solid #d4dfe4;padding:12px 5%;display:flex;gap:22px;align-items:center;flex-wrap:wrap;font-size:14px}nav a{text-decoration:none}main{max-width:1260px;margin:auto;padding:32px 30px 70px}header{background:#173044;color:white;border-radius:18px;padding:52px;margin-bottom:26px;position:relative;overflow:hidden}header:after{content:"";position:absolute;right:-80px;top:-100px;width:350px;height:350px;border:50px solid #287b7b44;border-radius:50%;pointer-events:none}.eyebrow{font-size:13px;letter-spacing:3px;color:#99d6d2}h1{font-size:43px;line-height:1.3;margin:18px 0}header p{max-width:780px;color:#d7e5ed}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:15px;margin-top:30px}.stat{border-top:2px solid #4b9d9c;padding-top:14px}.stat b{display:block;font-size:30px;font-variant-numeric:tabular-nums}.stat span{font-size:13px;color:#c4d8e3}section{background:white;border-radius:16px;padding:36px;margin:24px 0;scroll-margin-top:85px}h2{font-size:27px;line-height:1.45;margin:0 0 18px}h2 small{color:#167c80;font-size:14px;display:block;letter-spacing:2px;margin-bottom:7px}h3{font-size:19px;margin:16px 0 8px}.lead{font-size:19px;max-width:1000px}.muted,figcaption{color:#617685;font-size:13px}.callout{padding:18px 22px;background:#eff7f7;border-left:4px solid #167c80;border-radius:0 8px 8px 0;margin:18px 0}.warning{background:#fff3ee;border-color:#bd5048}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:24px}.grid2>div{padding:20px;background:#f5f8fa;border-radius:12px}figure{margin:25px 0}img{max-width:100%;height:auto}figure> a>img{width:100%}figcaption{margin-top:7px}table{border-collapse:collapse;width:100%;font-size:14px}th{background:#edf3f5;text-align:left;white-space:nowrap}td,th{padding:12px 14px;border-bottom:1px solid #e2eaee}td{font-variant-numeric:tabular-nums}tr:hover td{background:#f5fafa}.tablewrap{overflow:auto}select,button{font:inherit;border:1px solid #b9ccd3;border-radius:7px;background:white;padding:7px 12px;color:#173044;cursor:pointer}button{background:#167c80;color:white;border:0}label{margin-right:18px}.sample{border-top:1px solid #dbe4e9;padding-top:20px;margin-top:25px}.sample img{width:100%}summary{cursor:pointer;color:#167c80;padding:8px 0}.wipe{position:relative;max-width:850px;margin:12px auto;line-height:0}.wipe .over{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}input[type=range]{width:250px;vertical-align:middle;accent-color:#167c80}.pill{display:inline-block;background:#e4f3ee;color:#216747;padding:3px 12px;border-radius:20px;font-size:13px}.foot{padding:16px;color:#617685;font-size:13px}.negative{color:#bd5048;font-weight:bold}@media(max-width:800px){main{padding:12px}section{padding:20px}header{padding:28px}h1{font-size:31px}.stats{grid-template-columns:1fr 1fr}.grid2{grid-template-columns:1fr}nav{gap:12px}}@media print{nav,button,select,details,.noprint{display:none!important}body{background:white;font-size:11px}main{max-width:none;padding:0}header{padding:25px}header,h2,figure,.sample{break-inside:avoid}section{padding:12px;border:0;margin:10px 0}h1{font-size:28px}h2{font-size:21px}figure img{max-height:180mm;object-fit:contain}a{color:inherit;text-decoration:none}.stats b{font-size:23px}}'''
script='''const records=DATA;function refresh(){let exp=document.querySelector('#exp').value,m=document.querySelector('#metric').value;let rows=records.filter(r=>exp==='全部'||r['实验']===exp);document.querySelector('#metrics').innerHTML='<table><thead><tr><th>实验</th><th>评价组</th><th>数量</th><th>输入 '+m+'</th><th>复原 '+m+'</th><th>提升</th><th>PSNR改善比例</th></tr></thead><tbody>'+rows.map(r=>'<tr><td>'+r['实验']+'</td><td>'+r['评价组']+'</td><td>'+r['样本数']+'</td><td>'+r['输入'+m].toFixed(m==='PSNR'?3:4)+'</td><td>'+r['复原'+m].toFixed(m==='PSNR'?3:4)+'</td><td class="'+(r[m+'提升']<0?'negative':'')+'">'+(r[m+'提升']>=0?'+':'')+r[m+'提升'].toFixed(m==='PSNR'?3:4)+'</td><td>'+(r['PSNR改善比例']*100).toFixed(1)+'%</td></tr>').join('')+'</tbody></table>';}document.querySelectorAll('#exp,#metric').forEach(e=>e.addEventListener('change',refresh));refresh();document.querySelectorAll('input[type=range]').forEach(e=>e.addEventListener('input',()=>e.closest('details').querySelector('.over').style.clipPath='inset(0 '+(100-e.value)+'% 0 0)'));document.querySelector('#galleryFilter').addEventListener('change',e=>document.querySelectorAll('.sample[data-group]').forEach(a=>a.hidden=e.target.value!=='全部'&&a.dataset.group!==e.target.value));'''
page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>图像复原综合实验汇报</title><style>{css}</style></head><body>
<nav><strong>图像复原实验</strong><a href="#overview">总览</a><a href="#abc">ABC消融</a><a href="#cdd">CDD-11</a><a href="#five">五任务</a><a href="#images">图像证据</a><a href="#metricsSec">指标表</a><a href="#next">后续方案</a><button onclick="window.print()">打印 / 保存PDF</button></nav><main>
<header><div class="eyebrow">PROMPTIR · EXPERIMENT REVIEW · 2026.10.25</div><h1>图像复原综合实验汇报</h1><p>从提示层消融到混合退化与五任务扩展。基于本机保存的最终权重评价结果，汇总已完成工作、任务差异与后续实验依据。</p><div class="stats"><div class="stat"><b>5</b><span>完成训练与测试的模型运行</span></div><div class="stat"><b>127,059</b><span>五次运行合计训练步数</span></div><div class="stat"><b>6,542</b><span>正式评价次数，含复用测试样本</span></div><div class="stat"><b>全部完成</b><span>ABC、CDD-11、五任务基线</span></div></div></header>
<section id="overview"><h2><small>01 / 完成范围</small>三组实验回答不同问题</h2><p class="lead">ABC检验提示位置的影响，CDD-11检验单一与混合退化，五任务检验扩展到去模糊和低光后的表现。</p>{matrix}<div class="callout">全部使用最终预算权重做主测试。ABC各20,000步，CDD为37,059步，五任务为30,000步。6,542是模型评价次数，不能写成6,542张独立图像，也不能将不同数据集的PSNR合成一个排名。</div><div class="grid2"><div><h3>评价口径</h3><p>RGB float32输出裁至[0,1]，完整图中心裁为16的倍数，不缩放、不分块。PSNR/SSIM在量化前计算，SSIM使用7×7均匀窗口。PNG用于展示。</p></div><div><h3>结论边界</h3><p>所有运行均为单随机种子、CPU、128训练图块、batch=1的有限预算实验。已完成预算与核验，尚不能据此宣称充分收敛、统计显著或达到论文原训练预算。</p></div></div></section>
<section id="abc"><h2><small>02 / 提示层消融</small>没有一个提示设置在所有任务上最优</h2><p>A启用深、中、浅三层；B仅深层[3]；C仅浅层[1]。三组采用相同数据、采样顺序、学习率及20,000步预算。</p>{chart('01_ABC提示层消融差值','B/C相对A的完整测试差值。零线表示与A一致，左右方向表示提升或下降。')}<div class="grid2"><div><h3>任务相关的差异</h3><p>C在σ15、σ25和去雾上最高；B去雨最高；A在σ50上最高。B相对A去雾下降1.0068 dB，C提高0.2448 dB。PSNR与SSIM组均值排序一致。</p></div><div><h3>消融的实际含义</h3><p>关闭提示生成输出时保留交互层、降维层及网络结构，总模型参数量未减少。因此这是提示信号位置消融，不能写成模型压缩。尚未覆盖无提示、二层组合或多随机种子。</p></div></div><details><summary>查看去雾同图对比</summary><img src="复原图对比/ABC去雾低分同图对比.png" alt="ABC去雾同图对比"><p class="muted">沿用原ABC报告的低分样例：按三组逐图PSNR均值最低选取，用于描述困难样本，不代表平均表现。</p></details></section>
<section id="cdd"><h2><small>03 / CDD-11 混合退化</small>11类平均指标均改善，复杂组合仍然困难</h2><p class="lead">11类等权平均PSNR为 {cddavg:.4f} dB，SSIM为0.755299。每类200次，11类共享200个清晰场景。</p>{chart('02_CDD十一类输入与复原','每类200次完整测试。灰点为输入，绿点为复原，标注为复原值。')}<div class="callout">平均复原PSNR最低的类别为“低光加雾加雪”（19.8747 dB）。这支持将复杂混合退化作为后续分析对象，但不同退化强度与合成方式也影响难度，不能仅按退化数量推导因果。</div><p>训练侧1123个编号对应1119种GT像素，每个编号的11种退化完整遍历3次。原始重复GT组全部保留在训练侧；60个独立场景留出，所有退化版本随场景划分，防止同一清晰场景跨训练与验证。</p></section>
<section id="five"><h2><small>04 / 五任务扩展</small>去模糊是当前最明确的改进目标</h2>{chart('03_五任务输入与复原','去噪三种噪声仍属于同一任务。五任务共7个评价组，分别汇报，不混合为单一总分。')}<div class="callout warning"><strong>GoPro完整测试：ΔPSNR {gain:+.4f} dB。</strong>1,111帧中，{neg}帧（{negative:.1f}%）的PSNR低于退化输入。输入25.6401 dB，复原25.5181 dB；SSIM也略降。下面从帧分布与序列两层观察，避免只看总体均值。</div>{chart('05_GoPro逐帧与序列诊断','逐帧差值及各录制序列平均差值。相邻帧存在相关性，帧数不代表独立重复实验次数。')}<h3>原三任务上的表现也有所下降</h3>{chart('04_五任务与三任务A共同测试对照','逐图匹配804项共同测试，输入PSNR/SSIM一致。该比较为描述性比较，不是严格控制训练预算的消融。')}<p>三任务A每个任务约6,666–6,667次更新，五任务各6,000次更新；两者总步数、任务集合和学习率时间安排也不同。因此不能将差值全部归因于“新增任务干扰”，需要匹配预算的对照实验验证。</p></section>
<section id="training"><h2><small>05 / 训练过程</small>预算完成与收敛判断分开呈现</h2>{chart('06_独立小验证训练轨迹','三面板分别呈现各自验证口径。ABC可在同面板比较，CDD与五任务的验证样本和任务均值不同，不横向比较绝对分数。')}{chart('07_训练损失轨迹','训练L1按连续100步平均，最后不足100步按实际样本数平均。平滑曲线用于阅读，原始逐步日志随证据快照保留。')}<p>独立验证采用128中心裁剪，完整测试采用整图。验证均值只能用于训练过程分析，不能代替正式测试成绩。单次预算末端趋稳，也不足以证明全局最优或充分收敛。</p></section>
<section id="images"><h2><small>06 / 图像证据</small>代表性样例与失败样例同时展示</h2><p>代表图按“PSNR提升最接近组内中位数”自动选取，另展示GoPro提升最低的帧。黄色框为固定中心区域，不根据模型效果挑选局部。放大仅用于显示，数值指标仍来自原整图。</p><label class="noprint">筛选 <select id="galleryFilter"><option>全部</option><option>五任务</option><option>CDD</option></select></label>{gallery}</section>
<section id="metricsSec"><h2><small>07 / 可筛选指标表</small>所有正式结果保留精度与样本数</h2><p><label>实验 <select id="exp"><option>全部</option><option>A</option><option>B</option><option>C</option><option>CDD</option><option>五任务</option></select></label><label>指标 <select id="metric"><option>PSNR</option><option>SSIM</option></select></label><a href="数据与证据/综合指标汇总.csv">下载汇总CSV</a></p><div id="metrics" class="tablewrap"></div><p class="muted">PSNR单位为dB。改善比例指逐图PSNR高于输入的比例，仅作描述，不表示统计显著性。完整精度保存在CSV。</p></section>
<section id="next"><h2><small>08 / 下一轮实验</small>先定位去模糊问题，再改一个明确因素</h2><ol><li><strong>复查训练侧去模糊表现。</strong>使用保留的验证场景核对配对、动态范围、模糊输入版本和中心裁剪效果，对照当前整图结果。测试集只用于最终报告，不用于挑选超参数。</li><li><strong>预先写定一项对照。</strong>例如比较两种训练patch尺寸，或比较L1与另一种损失；一次只选择一个因素。固定任务集合、训练划分、步数、随机种子与评价协议。</li><li><strong>用验证集作选择。</strong>先做小规模可运行性检查，再完成预定预算和完整评价。若需要论证稳定提升，增加多个随机种子；若只完成一个种子，继续将结论限定为描述性结果。</li></ol><div class="callout">当前材料完成基线汇总，不启动新的训练。关于去模糊的可能原因（训练不足、图块上下文、任务竞争等）均作为待验证假设，不写成已证实结论。</div></section>
<section id="evidence"><h2><small>09 / 保存与复现</small>图表、指标与原始实验路径可追溯</h2><p><span class="pill">汇总核验 PASS</span> 已重新检查6,542条指标唯一性与数值，逐组重算均值；已核验报告选入原图的SHA。各实验的全量输出SHA核验记录已归档，本次未重新推理。</p><ul><li><a href="数据与证据/原始资料来源与SHA256.json">来源路径与SHA清单</a></li><li><a href="数据与证据/汇总核验.json">本次汇总核验</a></li><li><a href="数据与证据/样例选择与图像核验.json">样例选择规则和原图路径</a></li><li><a href="汇报讲稿与问答.md">汇报讲稿与答辩问答</a></li></ul><p>原图、GT、逐图float32数组及权重仍在E/F盘原实验目录。资料包包含本报告、图表、选入的原图、指标和证据快照，不包含全部训练数据、权重与全部float32数组。</p><p class="muted">来源限制：原三任务训练使用现有冻结子集（去噪5052、去雨192、去雾6000），并非完整OTS；五任务GoPro使用作者发布包，LOLv1采用固定第三方镜像，包SHA不证明与作者包字节相同。官方预训练论文指标复现是此前独立成果，不归入这五次从零训练的成绩。</p></section>
<footer class="foot">数据截至2026年10月25日。此报告可离线阅读；图表支持PNG和SVG导出。打印时可选择保存PDF。打开“汇报讲稿与问答.md”可查看约8–10分钟讲述顺序。</footer></main><script>const DATA={json.dumps(summary,ensure_ascii=False)};{script}</script></body></html>'''
worstseq=min(seqrows,key=lambda r:r['平均PSNR提升'])
diagnosis=f'序列 {worstseq["序列"]} 的{worstseq["帧数"]}帧全部出现PSNR下降，平均变化{worstseq["平均PSNR提升"]:+.3f} dB。全部帧的提升中位数为{float(np.median(delta)):+.4f} dB，说明总体平均下降与一部分较大退步有关，不能解释为每一帧都变差。该序列仅作为测试后诊断线索，不据此删除样本或挑选超参数。'
page=page.replace('<h3>原三任务上的表现也有所下降</h3>','<div class="callout warning">'+diagnosis+'</div><h3>原三任务上的表现也有所下降</h3>')
fallback=[{'实验':r['实验'],'评价组':r['评价组'],'样本数':r['样本数'],'输入':f'{r["输入PSNR"]:.3f}','复原':f'{r["复原PSNR"]:.3f}','提升':f'{r["PSNR提升"]:+.3f}'} for r in summary]
page=page.replace('<div id="metrics" class="tablewrap"></div>','<div id="metrics" class="tablewrap">'+table(fallback,[(k,k) for k in fallback[0]])+'</div>')
page=page.replace('<li><a href="汇报讲稿与问答.md">','<li><a href="综合实验汇报.pdf">阅读PDF版综合汇报</a></li><li><a href="汇报讲稿与问答.md">')
(OUT/'综合实验汇报.html').write_text(page,encoding='utf-8')
md=f'''# 图像复原综合实验汇报讲稿与问答

汇总日期：2026年10月25日。建议汇报8–10分钟，配合“综合实验汇报.html”。

## 1. 完成了什么（约1分钟）

本次在本机完成5次从零训练：ABC提示位置消融各20000步，CDD-11为37059步，五任务为30000步。累计127059步，完成6542次正式评价。这个数量包含相同图像在不同模型、噪声或退化设置下的重复评价，不等于6542张独立图像。

使用最终预算权重，统一保留输入、GT、复原PNG、量化前float32数组及逐图指标。模型均为原始完整PromptIR，在CPU上使用128图块、batch1、单随机种子。因此汇报定位为有限预算的实验基线。

## 2. ABC消融得到了什么（约2分钟）

展示图01。A使用深中浅三层提示，B仅深层，C仅浅层。关闭提示输出仍保留网络结构，参数总量没有减少。

C在低中噪声与去雾上最高，B去雨最高，A高噪声最高。B相对A去雾下降1.0068dB，C提高0.2448dB。结论是提示位置的收益与任务有关，不能说少层一定更好，也不能宣称单种子差异具有统计显著性。

## 3. CDD-11结果（约1分钟）

展示图02。完整测试200个清晰场景，每个场景11种退化，合计2200次。11类的平均PSNR和SSIM都高于输入，类等权平均PSNR22.2807dB、SSIM0.755299。低光加雾加雪最低，为19.8747dB。混合退化仍然困难，但不能仅凭类别数量判断原因。

## 4. 五任务的收益和失败（约2分钟）

展示图03和图05。去噪、去雨、去雾、低光增强组均值改善。GoPro去模糊输入PSNR25.6401dB，复原25.5181dB，平均下降{abs(gain):.4f}dB。{neg}/{len(blur)}帧PSNR下降，比例{negative:.1f}%。展示中位提升样例和最大退步样例，并说明这两类选图规则。

展示图04。五任务在原三任务共同804测试上均低于三任务A。五任务每个任务6000次更新，A每任务约6667次，学习率安排与任务集合也不同。该比较不能单独证明任务干扰，需要额外的受控实验。

## 5. 下一步（约1分钟）

先在独立验证数据中复查去模糊训练与推理的差异。再预先固定一项改动，例如训练patch尺寸或损失函数，保持其余条件一致。选取依据来自验证集，不根据正式测试结果反复调参。必要时增加随机种子验证稳定性。

## 常见问题

**是否复现了论文训练结果？** 此处汇总的是本机从零训练的有限预算实验。此前官方预训练权重的论文指标复现是独立成果，不能混为本次训练成绩。

**为什么是7个评价组却称五任务？** 去噪σ15、σ25、σ50是同一任务的三个噪声等级，其余四组各对应一个任务。

**训练结束是否等于收敛？** 完成约定步数、日志和权重核验说明执行完整，不保证充分收敛。128裁剪小验证与整图测试也不能混用。

**CDD是否有2200个独立场景？** 只有200个清晰测试场景，每个生成或提供11种退化版本。

**GoPro下降的原因是什么？** 目前已确认平均下降，但原因尚未通过对照实验确定。训练预算、图块上下文和多任务竞争是待验证假设，不能直接归因为其中一个。

**降低内存门槛是否改变指标？** 修改只影响队列何时启动，原整图评价、权重、数据和指标算法保持一致。此前退出后通过完成记录恢复，最终1930条记录与文件核验通过。

**数据集是否都是完整原版？** GoPro使用作者完整发布包，CDD使用固定官方版本；LOLv1是第三方固定镜像。原三任务训练沿用冻结子集，去雾6000对不等于完整OTS。报告中保留这些边界。

## 文件使用

首先打开“综合实验汇报.html”。高清图表包含PNG与SVG，复制到PPT可优先使用PNG，需编辑或缩放可用SVG。“数据与证据”包含完整精度指标、原始来源快照和哈希。“复原图对比”包含选中样例及原图。
'''
md=md.replace('## 5. 下一步',diagnosis+'\n\n## 5. 下一步')
(OUT/'汇报讲稿与问答.md').write_text(md,encoding='utf-8')
(OUT/'阅读说明.txt').write_text('先双击 综合实验汇报.html。报告完全离线，可筛选指标、切换PSNR/SSIM、拖动输入/复原对比，并通过浏览器打印保存PDF。\n高清图表：7张图，每张同时提供PNG和SVG。\n复原图对比：中位提升样例和失败样例，选择规则记录在数据与证据目录。\n汇报讲稿与问答.md：8–10分钟讲稿及答辩问答。\n数据与证据：原始指标快照、重算指标、来源SHA和核验记录。\n本资料包不包含全部训练数据、模型权重和逐图浮点数组。\n',encoding='utf-8')
print(json.dumps({'报告目录':str(OUT),'评价次数':len(allrows),'去模糊下降帧数':neg,'去模糊下降比例':negative,'来源文件数':len(sources),'样例数':len(examples),'训练统计':trainstats},ensure_ascii=False,indent=2))
