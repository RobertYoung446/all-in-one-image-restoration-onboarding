from pathlib import Path
import csv,json
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'06_实验报告/2026年10月25日_综合实验汇报'
pdfmetrics.registerFont(TTFont('Chinese','C:/Windows/Fonts/simhei.ttf'))
W,H=960,600; ink=colors.HexColor('#173044'); teal=colors.HexColor('#167c80'); gray=colors.HexColor('#617685')
c=canvas.Canvas(str(OUT/'综合实验汇报.pdf'),pagesize=(W,H));c.setTitle('图像复原综合实验汇报');c.setAuthor('实验结果汇总')
style=ParagraphStyle('body',fontName='Chinese',fontSize=13,leading=21,textColor=ink,wordWrap='CJK')
small=ParagraphStyle('small',parent=style,fontSize=10,leading=15,textColor=gray)
page=0
def text(s,x,y,w=860,sty=style):
 p=Paragraph(escape(s).replace('\n','<br/>'),sty);_,h=p.wrap(w,1000);p.drawOn(c,x,y-h);return y-h
def start(title,tag,sub=''):
 global page
 page+=1;c.setFillColor(colors.white);c.rect(0,0,W,H,fill=1,stroke=0)
 c.setFillColor(teal);c.rect(42,H-48,36,4,fill=1,stroke=0)
 c.setFont('Chinese',10);c.setFillColor(gray);c.drawString(90,H-48,tag)
 c.setFont('Chinese',25);c.setFillColor(ink);c.drawString(42,H-90,title)
 if sub:text(sub,42,H-108,876,small)
 c.setStrokeColor(colors.HexColor('#dce5ea'));c.line(42,35,W-42,35)
 c.setFont('Chinese',9);c.setFillColor(gray);c.drawString(42,21,'PromptIR 本机有限预算实验  /  数据截至 2026年10月25日');c.drawRightString(W-42,21,f'{page:02d}')
def end():c.showPage()
def pic(path,x,y,w,h):
 im=ImageReader(str(path));iw,ih=im.getSize();s=min(w/iw,h/ih);ww,hh=iw*s,ih*s;c.drawImage(im,x+(w-ww)/2,y+(h-hh)/2,width=ww,height=hh,mask='auto')
def note(s,y=98,w=876):
 c.setFillColor(colors.HexColor('#eff7f7'));c.roundRect(42,y-45,w,55,6,fill=1,stroke=0);text(s,56,y,w-28,small)
start('图像复原综合实验汇报','EXPERIMENT REVIEW','ABC提示层消融 · CDD-11混合退化 · 五任务基础实验')
c.setFillColor(ink);c.roundRect(42,270,876,170,14,fill=1,stroke=0)
for x,n,label in [(68,'5','完成的模型运行'),(285,'127,059','累计训练步数'),(502,'6,542','正式评价次数'),(719,'全部完成','训练、评价与归档')]:
 c.setFont('Chinese',32);c.setFillColor(colors.white);c.drawString(x,362,n);c.setFont('Chinese',12);c.setFillColor(colors.HexColor('#c5dbe5'));c.drawString(x,325,label)
text('核心结论：提示位置的收益依任务而变；CDD全部11类组均值改善；五任务去模糊仍是主要短板。',48,233,864)
text('本报告汇总最终预算权重的真实完整测试。累计评价数含相同场景跨模型、噪声和退化类型的重复使用，不代表独立图像数量。',48,177,864)
text('阅读顺序：实验设计 → 提示消融 → 扩展基线 → 失败诊断 → 图像证据 → 完整指标与后续计划。',48,110,864,small);end()
start('三组实验的比较范围','01 / 实验设计')
rows=[['实验','提示设置','训练预算','完整评价','比较性质'],['A / B / C','全部 / 仅深 / 仅浅','各20,000步','各804次','同预算、同采样消融'],['CDD-11','全部三层','37,059步','2,200次','11类单一及组合退化'],['五任务','全部三层','30,000步','1,930次','扩展去模糊和低光']]
t=Table(rows,colWidths=[125,180,150,130,291],rowHeights=[40]*4);t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Chinese'),('FONTSIZE',(0,0),(-1,-1),12),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf2f5')),('TEXTCOLOR',(0,0),(-1,-1),ink),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),12),('LINEBELOW',(0,0),(-1,-1),.5,colors.HexColor('#d5e0e5'))]));t.wrap(876,400);t.drawOn(c,42,292)
text('共同协议：原始完整PromptIR，从零初始化，单种子，CPU，128训练图块，batch=1。主测试使用最终预算权重。完整图中心裁为16倍数，不缩放、不分块。',48,253,864)
text('指标：RGB float32输出clamp后计算PSNR与SSIM（7×7均匀窗口）。PNG仅作展示。不同数据集的分数不合并为一个排名。',48,179,864)
note('完成约定预算不等于充分收敛。本机从零训练结果与此前官方预训练权重的论文指标复现分开记录。');end()
charts=[
('提示位置的收益随任务变化','02 / ABC受控消融','01_ABC提示层消融差值','C在低中噪声和去雾上最高，B去雨最高，A高噪声最高。B相对A去雾下降1.0068 dB，C提高0.2448 dB。','关闭提示输出时保留网络结构，总参数量不减少；没有二层、无提示或多种子实验，结论仅限本次设置。'),
('CDD-11的11类平均指标均改善','03 / 混合退化','02_CDD十一类输入与复原','11类等权平均PSNR 22.2807 dB，SSIM 0.755299。低光加雾加雪最低，为19.8747 dB。','每类200次，共享200个清晰场景。组均值改善不等于每张图均改善，2200次也不等于2200个独立场景。'),
('五任务去模糊尚未获得平均提升','04 / 五任务基线','03_五任务输入与复原','GoPro：输入25.6401 dB，复原25.5181 dB；其余任务的组均值改善。','去噪的σ15/25/50是三个评价等级，仍属于同一个任务。总计7个评价组、1930次测试。'),
('去模糊下降集中于特定测试序列','05 / 失败诊断','05_GoPro逐帧与序列诊断','414/1111帧（37.3%）PSNR下降，整体平均变化-0.1221 dB；逐帧提升中位数为+0.0162 dB。','GOPR0396_11_00的100帧均下降，平均-1.463 dB。该测试后线索不用于删样本或挑选超参数，原因仍待验证。'),
('五任务在共同804测试上低于三任务A','06 / 描述性比较','04_五任务与三任务A共同测试对照','逐样本匹配共同测试与输入指标，五个评价组均值下降。该比较提供现象线索。','三任务A每任务约6667次更新，五任务各6000次；任务集合、总预算及学习率安排不同，不能单独归因于任务干扰。'),
('训练验证曲线必须按各自口径解读','07 / 训练轨迹','06_独立小验证训练轨迹','ABC各40轮小验证，CDD 33轮，五任务30轮。验证均使用128中心裁剪。','各面板的验证数据和任务均值不同，不能比较绝对分数；小验证也不能代替整图正式测试。'),
('损失下降体现训练过程，不保证充分收敛','08 / 训练轨迹','07_训练损失轨迹','按连续100步平均L1损失，末段不足100步按实际记录平均。完整逐步日志已归档。','所有训练日志步数连续，预算真实完成。图中平滑仅为可读性，不改变原始训练记录。')]
for title,tag,file,sub,foot in charts:
 start(title,tag,sub);pic(OUT/'高清图表'/(file+'.png'),42,125,876,325);note(foot);end()
examples=json.loads((OUT/'数据与证据/样例选择与图像核验.json').read_text(encoding='utf-8'))
for e in [examples[0],examples[1],examples[2],examples[5]]:
 start(e['实验']+'：'+e['评价组']+'图像证据','09 / 代表性与失败样例',e['选择规则']+'。样本：'+e['样本'])
 pic(OUT/e['对比图'],42,100,876,365)
 note(f'ΔPSNR {e["PSNR提升"]:+.3f} dB，ΔSSIM {e["SSIM提升"]:+.4f}。黄色框为固定中心区域；放大仅用于展示，指标来自原整图。',y=90);end()
with (OUT/'数据与证据/综合指标汇总.csv').open(encoding='utf-8-sig') as f: summaries=list(csv.DictReader(f))
for exps,title in [(['A','B','C'],'ABC完整测试指标'),(['CDD'],'CDD-11完整测试指标'),(['五任务'],'五任务完整测试指标')]:
 start(title,'10 / 完整指标','PSNR单位为dB。完整精度见综合指标汇总.csv；组内均值已从逐图指标重新核算。')
 rows=[['实验','评价组','数量','输入PSNR','复原PSNR','ΔPSNR','复原SSIM']]
 for r in summaries:
  if r['实验'] in exps:rows.append([r['实验'],r['评价组'].replace('去噪_','去噪 ').replace('去雾_SOTS户外','SOTS户外').replace('去雨_Rain100L','Rain100L'),r['样本数'],f'{float(r["输入PSNR"]):.3f}',f'{float(r["复原PSNR"]):.3f}',f'{float(r["PSNR提升"]):+.3f}',f'{float(r["复原SSIM"]):.4f}'])
 rh=22 if len(rows)>12 else 29
 t=Table(rows,colWidths=[70,222,70,125,125,125,139],rowHeights=[rh]*len(rows))
 t.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Chinese'),('FONTSIZE',(0,0),(-1,-1),11),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf2f5')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f9fa')]),('TEXTCOLOR',(0,0),(-1,-1),ink),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),9),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#dce5ea'))]));t.wrap(876,400);t.drawOn(c,42,447-rh*len(rows))
 text('SSIM与输入的对比、逐图改善比例及完整逐图记录，可在离线HTML和CSV中查看。',48,67,864,small);end()
start('下一轮只改一个因素，并以验证集作选择','11 / 后续实验')
y=445
for title,body in [('先定位','在保留验证场景复查去模糊配对、动态范围、blur输入版本以及训练裁剪与整图推理差异。测试后的序列诊断仅作研究线索。'),('再定义对照','选择一项明确改变，例如训练patch尺寸或损失函数。固定任务集合、划分、预算、种子、最终权重选取与评价算法。'),('最后验证稳定性','先做可运行性检查，再完成预定预算与完整评价。需要论证稳定提升时，增加随机种子；单种子继续表述为描述性结果。')]:
 c.setFont('Chinese',18);c.setFillColor(teal);c.drawString(48,y,title);text(body,210,y+5,690);y-=105
note('训练不足、上下文不足和任务竞争目前均为假设。当前汇总不启动新训练，也不根据正式测试成绩反复调整参数。');end()
start('结果与证据已经保存，可追溯到原实验','12 / 保存与边界')
y=444
for title,body in [('此次复核','6542条指标数量与唯一性、有限数值、逐组均值；804项共同测试的输入指标一致；选入报告原图的SHA。全量原始输出SHA通过依据各实验既有核验记录。'),('资料构成','离线交互HTML、此PDF、7张PNG/SVG科研图、6组新选样例及ABC同图对比、汇报讲稿、指标CSV、原始来源快照与SHA清单。'),('来源限制','原三任务沿用冻结训练子集，去雾6000对并非完整OTS。GoPro采用作者发布包，LOLv1采用固定第三方镜像；镜像包SHA不证明与作者包字节一致。'),('数据在哪里','综合材料位于AllinOne/06_实验报告/2026年10月25日_综合实验汇报。全部权重、输入、GT和逐图float32数组仍在E/F盘原实验目录。')]:
 c.setFont('Chinese',16);c.setFillColor(teal);c.drawString(48,y,title);text(body,175,y+5,725);y-=90
end();c.save();print('已生成PDF，页数：',page)
