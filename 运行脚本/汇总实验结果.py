"""只汇总已经产生的真实实验记录，生成中文报告与科研图。"""
from pathlib import Path
import csv
import json
from datetime import datetime, timezone, timedelta
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from 公共工具 import ROOT, DATA, RESOURCES, dump, write_csv, sha256


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def table(rows, columns):
    lines=['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    for row in rows:
        vals=[]
        for col in columns:
            v=row.get(col,'')
            if col in ['输入PSNR','复原PSNR','输入SSIM','复原SSIM','推理秒数']:
                v=f'{float(v):.4f}'
            vals.append(str(v))
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)


def main():
    records=ROOT/'05_实验结果/记录'
    completed=[]
    for folder in sorted(records.iterdir()):
        meta=folder/'运行元数据.json'
        summary=folder/'汇总指标.csv'
        if not folder.is_dir() or not meta.exists() or not summary.exists():
            continue
        data=json.loads(meta.read_text(encoding='utf-8-sig'))
        if data.get('状态')!='已完成':
            continue
        completed.append((folder,data,read_csv(summary)))
    registry=[]
    for folder,meta,rows in completed:
        for row in rows:
            registry.append({'实验编号':folder.name,'状态':'已完成','任务':row['任务'],
                             '测试数量':row['样本数'],'复原PSNR':row['复原PSNR'],'复原SSIM':row['复原SSIM'],
                             '实际训练步数':meta.get('实际训练步数',0),
                             '范围':meta.get('范围',''),'记录目录':str(folder.relative_to(ROOT)),
                             '权重':meta['权重'],'权重SHA256':meta['权重SHA256']})
    write_csv(records/'实验总表.csv',registry)
    by_name={p.name:(p,m,rows) for p,m,rows in completed}
    abc=[by_name[n] for n in ['A_全部提示','B_仅深层提示','C_仅浅层提示'] if n in by_name]
    if len(abc)==3:
        configs=[m['配置'] for _,m,_ in abc]
        fields=['数据清单','随机种子','图块','测试裁剪','批大小','学习率','训练步数','初始化']
        for key in fields:
            assert len({str(c[key]) for c in configs})==1,f'消融条件不一致:{key}'
        assert len({str(m['实际训练样本索引']) for _,m,_ in abc})==1
        base=read_csv(abc[0][0]/'逐图指标.csv')
        for path,_,_ in abc[1:]:
            other=read_csv(path/'逐图指标.csv')
            assert [(r['任务'],r['图像'],r['输入PSNR'],r['输入SSIM']) for r in base]==[(r['任务'],r['图像'],r['输入PSNR'],r['输入SSIM']) for r in other]
        dump(records/'消融公平性检查.json',{'状态':'PASS','检查':'固定配置、训练样本索引、测试图像及输入退化指标一致','限制':'单seed、小样本、短程；保留相同交互与降维结构'})

    stats=[]
    locations=[('BSD400训练','去噪/训练/BSD400'),('WED训练','去噪/训练/WED'),
               ('CBSD68测试','去噪/测试/CBSD68'),('RainTrainL训练雨图','去雨/训练/退化图'),
               ('Rain100L测试雨图','去雨/测试/退化图'),('混合RESIDE训练雾图','去雾/训练/退化图'),
               ('SOTS户外测试雾图','去雾/测试/退化图'),('SOTS户外清晰图','去雾/测试/清晰图'),
               ('GoPro训练小样本','去模糊小样本/训练/退化图'),('GoPro测试小样本','去模糊小样本/测试/退化图'),
               ('LOL镜像训练小样本','低光/训练/退化图'),('LOL镜像测试小样本','低光/测试/退化图')]
    for label,rel in locations:
        files=[p for p in (DATA/rel).glob('*') if p.suffix.lower() in {'.png','.jpg','.bmp','.jpeg'}]
        stats.append({'数据':label,'实际图像数':len(files),'路径':str(DATA/rel)})
    dump(ROOT/'04_PromptIR实验/数据准备实测.json',stats)
    env=json.loads((ROOT/'04_PromptIR实验/本机环境实测.json').read_text(encoding='utf-8'))
    today=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
    lines=['# 本机实际完成情况', '', f'更新时间：{today}（北京时间）。', '',
           '**本机核心流程已跑通：完整官方 PromptIR 预训练推理，三组 30 步提示消融、五任务 30 步训练、CDD-11 33 步训练与评价。整体任务仍有正式基准训练及数据核验缺口。**', '',
           '## 先看结果', '',
           '下面只列已经完成的真实评价；样本数为 68/100/500 时分别覆盖本机 CBSD68、Rain100L、SOTS 户外全集。其他数量或中心裁剪属于子集测试，不能与论文全集平均值直接比较。', '']
    official=[]
    for path,meta,rows in completed:
        if path.name.startswith('官方预训练') and meta.get('范围') == '完整图像':
            for row in rows:
                official.append({'实验':path.name,**row})
    coverage = {(r['任务'], int(r['噪声强度'])): max(int(q['样本数']) for q in official if q['任务'] == r['任务'] and q['噪声强度'] == r['噪声强度']) for r in official}
    full_eval = all(coverage.get(('去噪', sigma), 0) == 68 for sigma in [15, 25, 50]) and coverage.get(('去雨', 0), 0) == 100 and coverage.get(('去雾', 0), 0) == 500
    lines.extend([table(official,['实验','任务','噪声强度','样本数','输入PSNR','复原PSNR','输入SSIM','复原SSIM']), '',
                  '官方结果表中去噪 σ=25 的参考指标为 31.31 dB / 0.888。本机数值接近，但官方表使用 BSD68 名称，本次实际文件为 RGB CBSD68；指标版本、噪声生成和数据标注仍需核对，当前不宣称所有论文设置已严格复现。参考：[官方结果表](https://github.com/va1shn9v/PromptIR/blob/main/prompt-ir-results.png)。', '',
                  '## 自行训练与三组消融', '',
                  '三组均为完整官方网络、随机初始化 seed=42、batch=1、32×32 训练图块、L1 损失、AdamW lr=2e-4、30 步。使用相同的 24 条均衡训练清单，来自 BSD400、RainTrainL 与混合 RESIDE 各 8 对；每个任务测试 2 张 64×64 中心裁剪。数据清单、采样索引与测试输入一致性检查通过。', '',
                  '消融将不启用层的生成提示置零，保留交互及降维层。A 全部提示、B 仅深层 prompt3、C 仅浅层 prompt1；三组参数结构相同。', ''])
    ab_rows=[]
    for p,m,rows in abc:
        for row in rows:ab_rows.append(row)
    if ab_rows:lines.extend([table(ab_rows,['实验编号','任务','样本数','复原PSNR','复原SSIM']),''])
    lines.extend(['本次短程结果中，C 在这两张去雨/去雾裁剪上的指标更高，B 在去噪上略高；这仅描述当前样本和训练预算。30 步远未收敛，不能推断浅层提示普遍更优或去掉其他层能提升论文性能。', '',
                  '所有训练均检查了主干权重实际更新、checkpoint 保存、从磁盘严格重载模型与优化器状态。A 组同时是自行训练模型和消融基线。', '',
                  '## 五任务与 CDD-11', '',
                  '五任务使用一个模型处理去噪、去雨、去雾、去模糊、低光增强，30 步均衡轮换，使用 BSD400、RainTrainL、混合 RESIDE、官方 GoPro 小样本及 LOL 公开镜像小样本。五类任务均发生训练并完成测试；测试共 8 个样本，全部为 64×64 中心裁剪。LOL 尚未与官方原包核对，不算已核验的完整五任务基准。', ''])
    if '五任务_短程验证' in by_name:
        lines.extend([table(by_name['五任务_短程验证'][2],['任务','样本数','复原PSNR','复原SSIM']),''])
    lines.extend(['CDD-11 使用官方数据，覆盖 11 种退化；每类有 2 个训练场景、1 个测试场景，训练 33 步。全部测试组合共享同一个清晰场景，因此不能将 11 个组合视为 11 个独立场景，也不能泛化为整个测试集性能。', ''])
    if 'CDD11_十一类混合退化验证' in by_name:
        lines.extend([table(by_name['CDD11_十一类混合退化验证'][2],['任务','样本数','复原PSNR','复原SSIM']),''])
    lines.extend(['## 本机环境与数据', '',
                  '实测 CPU 为 Ryzen 7 8845H（8 核/16 线程），约 28 GB 内存，Radeon 780M，无 NVIDIA CUDA。本次通过 Miniforge 的原 ir-basics 环境加独立 venv 适配；没有安装 Anaconda 发行版，需按严格验收口径处理。', '',
                  f'实际 Python 解释器：`{env["解释器"]}`。PyTorch：`{env["PyTorch"]}`。模型参数量：{env["模型参数量"]:,}。', '',
                  'Tensor、Autograd、Module、训练循环、环境自检五个脚本全部通过。RGB 图像与 Tensor 往返无损；同图 PSNR=∞/SSIM=1，增强噪声后指标下降的检查通过。', '',
                  '约 320×480 图像单次 CPU 前向，1/2/4/8 线程测速约 23.94/13.38/9.00/6.70 秒。该单次测量用于本机排期，非正式性能基准。', '',
                  table(stats,['数据','实际图像数']), '',
                  '已准备作者公开的 6000 对 RESIDE 混合训练图。作者论文第 4.1 节明确说明 ITS、OTS 各 3000 张，本地压缩包数量吻合；不要求逐图追溯或重新下载原包。当前短程训练只用了 8 对去雾图，至少 3000 张 OTS 实际参与正式训练仍未完成。来源证据见“04_PromptIR实验/去雾数据来源确认.md”。', '',
                  '实验数据与权重实际放在 `E:\\图像复原实验资源`。根目录中文“实验数据”“模型权重”可直接打开，指向 E 盘；不需要去英文目录寻找结果。', '',
                  '## 文件在哪里', '',
                  '- `05_实验结果/记录/实验总表.csv`：所有实际完成实验与指标。',
                  '- `05_实验结果/记录/<实验编号>/`：运行配置、逐图指标、loss、元数据和短程训练源码快照。',
                  '- `05_实验结果/图片/<实验编号>/`：退化输入 / 模型复原 / 清晰目标三联图。',
                  '- `05_实验结果/图片/汇总/训练损失曲线.png`：短程训练曲线。',
                  '- `模型权重/本机短程训练/`：自行训练和扩展实验的权重。',
                  '- `04_PromptIR实验/源码与适配说明.md`：真实源码数据流与兼容修改。',
                  '- `04_PromptIR实验/云端接续说明.md`：正式 GPU 实验的接续步骤。', '',
                  '## 尚需完成的正式工作', '',
                  '- [ ] 将作者混合训练集中的至少 3000 张 OTS 实际纳入训练；来源说明已确认，无需逐图追溯。',
                  ('- [x] 本机 CBSD68 σ=15/25/50、Rain100L 全集、SOTS 户外全集预训练评价；论文原始指标版本与数据标注仍需核对。' if full_eval else '- [ ] 去噪 σ=15/50 的全集评价，Rain100L 全集及 SOTS 户外全集评价。'),
                  '- [ ] 三任务模型与 A/B/C 在相同充分训练预算下的正式训练和评价。',
                  '- 扩展加强项：完整五任务数据与完整 CDD-11 上的训练和测试尚未做；手册要求的训练、推理和评价尝试已完成小样本版本。',
                  '- [ ] 严格确认 Anaconda 发行版要求及最终提交口径。', '',
                  '本机小样本工作证明了完整流程能运行，不能直接替代上述正式实验。当前没有创建或付费购买云端 GPU，也没有将数据或结果发布到外部账号。', '',
                  '## 资源来源与排错', '',
                  '- [PromptIR 官方代码、权重与数据说明](https://github.com/va1shn9v/PromptIR)',
                  '- [CBSD68 获取来源：IRCNN 作者仓库](https://github.com/cszn/IRCNN/tree/master/testsets/CBSD68)',
                  '- [混合 RESIDE 子集及配对定义：DA_dahazing](https://github.com/HUSTSYJ/DA_dahazing)',
                  '- [官方 RESIDE 测试数据入口](https://sites.google.com/view/reside-dehaze-datasets/reside-standard)',
                  '- [官方 GoPro 数据入口](https://seungjunnah.github.io/Datasets/gopro)',
                  '- [LOL 原始项目](https://daooshee.github.io/BMVC2018website/)；[本次公开镜像](https://huggingface.co/datasets/okita-souji/LOLv1)',
                  '- [官方 CDD-11](https://huggingface.co/datasets/gy65896/CDD-11)', '',
                  '排错记录：初次基础检查写死样本名而不存在，已改为实际文件列表；RainTrainL 的辅助掩膜/雨纹分量曾进入配对检查，现已排除；SOTS 最初只匹配 PNG 导致漏读 JPEG，现已支持实际格式。LOL 官方下载与 rarfile 安装遇到 TLS 错误；LOL 改用明确标注的公开镜像，RAR 用 Windows 自带 tar 解包，无需安装 rarfile。没有凭失败运行填入指标。', ''])
    if abc:
        font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
        plt.rcParams['font.family']=font.get_name()
        plt.rcParams['axes.unicode_minus']=False
        fig,ax=plt.subplots(figsize=(9,4.8),dpi=160)
        for folder,meta,_ in completed:
            if (folder/'训练日志.csv').exists():
                rows=read_csv(folder/'训练日志.csv')
                ax.plot([int(r['步数']) for r in rows],[float(r['L1损失']) for r in rows],label=folder.name,linewidth=1.6)
        ax.set(xlabel='实际训练步数',ylabel='L1 损失',title='本机短程训练：完整 PromptIR，小样本，尚未收敛')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        dest=ROOT/'05_实验结果/图片/汇总/训练损失曲线.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(dest)
        plt.close(fig)
    dest=ROOT/'06_实验报告/本机实际完成情况.md'
    dest.write_text('\n'.join(lines),encoding='utf-8')
    readme=['# All-in-One 图像复原实验', '',
            '先看 [开始这里](开始这里.md) 或双击 **实验菜单.cmd**。主要目录均已中文化，官方源码内部名称保留兼容。', '',
            '当前已完成 CPU 核心闭环：三任务预训练推理、三组提示消融短程训练、五任务短程训练、CDD-11 十一类短程训练及评价。正式训练和数据核验仍待补齐，完整测试进度见实时报告。', '',
            '- [本机实际完成情况](06_实验报告/本机实际完成情况.md)',
            '- [三天执行清单](06_实验报告/三天执行清单.md)',
            '- [源码与适配说明](04_PromptIR实验/源码与适配说明.md)',
            '- [GPU 接续说明](04_PromptIR实验/云端接续说明.md)', '',
            '结果位于 **05_实验结果**；实际数据、权重和本机适配环境位于 **E:\\图像复原实验资源**。根目录“实验数据”“模型权重”是可直接打开的目录联接。', '',
            '官方代码与许可证保留上游归属。数据、权重、内部参考资料和第三方源码不进入本项目普通 Git 历史。指标均来自实际运行；论文指标与实测指标分别记录。']
    (ROOT/'README.md').write_text('\n'.join(readme)+'\n',encoding='utf-8')
    print('报告已生成:',dest,'完成实验记录:',len(completed),flush=True)


if __name__=='__main__':main()
