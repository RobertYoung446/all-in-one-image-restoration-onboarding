# -*- coding: utf-8 -*-
"""生成通俗易懂、主讲实干过程的 A4 纵向《阶段工作总结报告_大白话版.pdf》，并执行完整性核验。"""

from html import escape
from pathlib import Path
from urllib.parse import unquote
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
RES_ROOT = Path(os.environ.get("IR_RESOURCE_ROOT", r"E:\图像复原实验资源"))
REPORT_1025 = ROOT / "06_实验报告" / "2026年10月25日_综合实验汇报"
PRETRAIN_DIR = RES_ROOT / "论文指标复现" / "2026年10月12日_官方协议完整评价"
OUT_DIR = ROOT / "06_实验报告" / "阶段工作总结汇报"
FIG_DIR = OUT_DIR / "配图"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def find_edge_binary() -> Path:
    for p in [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError("未找到本机 Microsoft Edge / Chrome 以执行 PDF 渲染")


def load_verified_metrics():
    with (PRETRAIN_DIR / "论文对照.csv").open(encoding="utf-8-sig") as f:
        pretrain_rows = list(csv.DictReader(f))
    with (REPORT_1025 / "数据与证据" / "综合指标汇总.csv").open(encoding="utf-8-sig") as f:
        summary_rows = list(csv.DictReader(f))
    assert len(pretrain_rows) == 5 and sum(int(r["样本数"]) for r in pretrain_rows) == 804
    assert len(summary_rows) == 33 and sum(int(r["样本数"]) for r in summary_rows) == 6542
    return pretrain_rows, summary_rows


def build_plain_html(pretrain_rows, summary_rows) -> str:
    def fig_uri(fname: str) -> str:
        fp = FIG_DIR / fname
        assert fp.is_file(), f"缺少配图: {fp}"
        return fp.resolve().as_uri()

    plain_pt_names = {
        "去噪_σ15": ("去噪（轻度噪点 15）", "几乎分毫不差"),
        "去噪_σ25": ("去噪（中度噪点 25）", "几乎分毫不差"),
        "去噪_σ50": ("去噪（重度噪点 50）", "几乎分毫不差"),
        "去雾_SOTS户外": ("去雾（室外雾天照片）", "几乎分毫不差"),
        "去雨_Rain100L": ("去雨（带雨丝照片）", "与开源社区其他人实测一致，如实记录"),
    }
    pt_order = ["去噪_σ15", "去噪_σ25", "去噪_σ50", "去雾_SOTS户外", "去雨_Rain100L"]
    pt_map = {r["组别"]: r for r in pretrain_rows}
    pt_trs = []
    for k in pt_order:
        r = pt_map[k]
        label, note = plain_pt_names[k]
        p_own, p_ref, p_diff = float(r["本机PSNR"]), float(r["论文PSNR"]), float(r["PSNR差值"])
        s_own, s_ref = float(r["本机SSIM"]), float(r["论文SSIM"])
        pt_trs.append(
            f"<tr>"
            f"<td><b>{escape(label)}</b></td>"
            f"<td class='c'>{escape(r['样本数'])} 张</td>"
            f"<td class='c'>{p_ref:.2f} / {s_ref:.3f}</td>"
            f"<td class='c'><b>{p_own:.2f} / {s_own:.4f}</b></td>"
            f"<td class='r'>{p_diff:+.3f} 分</td>"
            f"<td>{escape(note)}</td>"
            f"</tr>"
        )

    by_exp = {}
    for r in summary_rows:
        by_exp.setdefault(r["实验"], {})[r["评价组"]] = r

    abc_meta = [
        ("去噪_σ15", "轻度去噪 15 (68张)", "C（只开浅层）略高"),
        ("去噪_σ25", "中度去噪 25 (68张)", "C（只开浅层）略高"),
        ("去噪_σ50", "重度去噪 50 (68张)", "A（3 层全开）最稳"),
        ("去雨_Rain100L", "去雨测试 (100张)", "B（只开深层）最好"),
        ("去雾_SOTS户外", "室外去雾 (500张)", "C（只开浅层）明显最好"),
    ]
    abc_trs = []
    for g, label, verdict in abc_meta:
        ra, rb, rc = by_exp["A"][g], by_exp["B"][g], by_exp["C"][g]
        pin = float(ra["输入PSNR"])
        pa, pb, pc = float(ra["复原PSNR"]), float(rb["复原PSNR"]), float(rc["复原PSNR"])
        best = "A" if pa >= max(pb, pc) else ("B" if pb >= pc else "C")
        sa = f"<b>{pa:.2f} 分</b>" if best == "A" else f"{pa:.2f} 分"
        sb = f"<b>{pb:.2f} 分</b> ({pb-pa:+.2f})" if best == "B" else f"{pb:.2f} 分 ({pb-pa:+.2f})"
        sc = f"<b>{pc:.2f} 分</b> ({pc-pa:+.2f})" if best == "C" else f"{pc:.2f} 分 ({pc-pa:+.2f})"
        abc_trs.append(
            f"<tr>"
            f"<td><b>{escape(label)}</b></td>"
            f"<td class='c'>{pin:.2f} 分</td>"
            f"<td class='c'>{sa}</td>"
            f"<td class='c'>{sb}</td>"
            f"<td class='c'>{sc}</td>"
            f"<td><b class='teal'>{escape(verdict)}</b></td>"
            f"</tr>"
        )

    cdd_rows = [r for r in summary_rows if r["实验"] == "CDD"]
    cdd_trs = []
    for r in cdd_rows:
        cdd_trs.append(
            f"<tr>"
            f"<td><b>{escape(r['评价组'])}</b></td>"
            f"<td class='c'>200 张</td>"
            f"<td class='r'>{float(r['输入PSNR']):.2f} 分</td>"
            f"<td class='r'><b>{float(r['复原PSNR']):.2f} 分</b></td>"
            f"<td class='r pos'><b>{float(r['PSNR提升']):+.2f} 分</b></td>"
            f"<td class='r'>{float(r['PSNR改善比例'])*100:.1f}% 变好</td>"
            f"</tr>"
        )
    avg_in = sum(float(r["输入PSNR"]) for r in cdd_rows) / len(cdd_rows)
    avg_out = sum(float(r["复原PSNR"]) for r in cdd_rows) / len(cdd_rows)
    avg_imp = sum(float(r["PSNR改善比例"]) for r in cdd_rows) / len(cdd_rows)
    cdd_trs.append(
        f"<tr class='sum-row'>"
        f"<td><b>11 种坏天气总平均</b></td>"
        f"<td class='c'><b>2,200 张次</b></td>"
        f"<td class='r'><b>{avg_in:.2f} 分</b></td>"
        f"<td class='r'><b>{avg_out:.2f} 分</b></td>"
        f"<td class='r pos'><b>{avg_out - avg_in:+.2f} 分</b></td>"
        f"<td class='r'><b>{avg_imp*100:.1f}% 变好</b></td>"
        f"</tr>"
    )

    five_meta = [
        ("去噪_σ15", "去噪（轻度噪点 15）"),
        ("去噪_σ25", "去噪（中度噪点 25）"),
        ("去噪_σ50", "去噪（重度噪点 50）"),
        ("去雨_Rain100L", "去雨（Rain100L）"),
        ("去雾_SOTS户外", "去雾（室外雾图）"),
        ("低光增强", "夜景低光提亮（LOLv1）"),
        ("去模糊", "运动去模糊（GoPro 晃动模糊）"),
    ]
    five_map = by_exp["五任务"]
    five_trs = []
    for g, label in five_meta:
        r = five_map[g]
        pin, pout, dp = float(r["输入PSNR"]), float(r["复原PSNR"]), float(r["PSNR提升"])
        imp = float(r["PSNR改善比例"]) * 100
        cls = "neg" if dp < 0 else "pos"
        imp_txt = f"{imp:.1f}% 变清楚（697/1111 张变好）" if g == "去模糊" else f"{imp:.1f}% 变清楚"
        five_trs.append(
            f"<tr>"
            f"<td><b>{escape(label)}</b></td>"
            f"<td class='c'>{escape(r['样本数'])} 张</td>"
            f"<td class='r'>{pin:.2f} 分</td>"
            f"<td class='r'><b>{pout:.2f} 分</b></td>"
            f"<td class='r {cls}'><b>{dp:+.2f} 分</b></td>"
            f"<td>{escape(imp_txt)}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>All-in-One 图像复原实验：阶段工作实录汇报（大白话版）</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 15mm 13mm 16mm 13mm;
    @top-left {{
      content: "北航 MC2 实验室生产实习（任务三）& 课题组阶段进展汇报";
      font-family: "Microsoft YaHei", "SimHei", sans-serif;
      font-size: 7.8pt;
      color: #5b7080;
    }}
    @top-right {{
      content: "阶段工作实录（我具体做了哪些工作）";
      font-family: "Microsoft YaHei", "SimHei", sans-serif;
      font-size: 7.8pt;
      color: #5b7080;
    }}
    @bottom-left {{
      content: "All-in-One 图像复原实验（PromptIR）工作总结 · 通俗汇报版";
      font-family: "Microsoft YaHei", "SimHei", sans-serif;
      font-size: 7.8pt;
      color: #5b7080;
    }}
    @bottom-right {{
      content: "第 " counter(page) " 页 / 共 " counter(pages) " 页";
      font-family: "Microsoft YaHei", "SimHei", sans-serif;
      font-size: 8pt;
      font-weight: 700;
      color: #173044;
    }}
  }}
  * {{ box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", "SimHei", sans-serif;
    font-size: 9.4pt;
    line-height: 1.6;
    color: #182c3c;
    background: #ffffff;
  }}
  .hero {{
    background: linear-gradient(135deg, #17374d 0%, #165b68 100%);
    color: #ffffff;
    padding: 15px 18px 13px 18px;
    border-radius: 7px;
    margin-bottom: 10px;
  }}
  .hero-tag {{
    font-size: 8.2pt;
    letter-spacing: 0.6px;
    color: #9be8eb;
    font-weight: 700;
    margin-bottom: 3px;
  }}
  .hero h1 {{
    margin: 0 0 6px 0;
    font-size: 17.5pt;
    line-height: 1.28;
    font-weight: 700;
  }}
  .hero-meta {{
    font-size: 8.5pt;
    line-height: 1.55;
    color: #dcebf2;
  }}
  .hero-meta a {{ color: #a3f0f3; text-decoration: none; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 11px;
    break-inside: avoid;
  }}
  .kpi-card {{
    background: #f4f9fa;
    border: 1px solid #cfe0e6;
    border-top: 3px solid #147478;
    border-radius: 5px;
    padding: 7px 8px;
    text-align: center;
  }}
  .kpi-num {{ font-size: 13.5pt; font-weight: 700; color: #147478; line-height: 1.25; }}
  .kpi-lbl {{ font-size: 7.7pt; color: #4e6475; line-height: 1.35; margin-top: 2px; }}
  h2 {{
    font-size: 12pt;
    color: #163247;
    background: #f0f6f8;
    border-left: 4.5px solid #147478;
    padding: 4.5px 10px;
    margin: 13px 0 7px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul {{ margin: 3px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 4px; text-align: justify; }}
  .callout {{
    background: #eef8f7;
    border: 1px solid #b6dad8;
    border-left: 3.5px solid #147478;
    border-radius: 4px;
    padding: 7px 10px;
    font-size: 8.7pt;
    margin: 6px 0 8px 0;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 8px 0;
    font-size: 8.3pt;
  }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
  th {{
    background: #e3eff3;
    color: #163247;
    font-weight: 700;
    padding: 5px 6px;
    border-top: 1.3px solid #163247;
    border-bottom: 1px solid #163247;
    text-align: center;
  }}
  td {{
    padding: 4.5px 6px;
    border-bottom: 0.6px solid #d4e0e6;
    vertical-align: middle;
  }}
  tbody tr:nth-child(even) {{ background: #f8fbfc; }}
  tbody tr:last-child td {{ border-bottom: 1.3px solid #163247; }}
  .sum-row td {{ background: #e9f3f5 !important; border-top: 0.9px solid #163247; }}
  .c {{ text-align: center; }}
  .r {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block;
    background: #dff3f1;
    color: #0d6366;
    font-weight: 700;
    padding: 1.5px 7px;
    border-radius: 10px;
    font-size: 7.7pt;
  }}
  .badge-next {{
    display: inline-block;
    background: #edf1f6;
    color: #3d566a;
    font-weight: 700;
    padding: 1.5px 7px;
    border-radius: 10px;
    font-size: 7.7pt;
  }}
  .teal {{ color: #116b6f; }}
  .pos {{ color: #0e6f57; }}
  .neg {{ color: #b83a2a; }}
  .fig-block {{
    margin: 7px 0 9px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-block img {{
    max-width: 98%;
    max-height: 215px;
    width: auto;
    height: auto;
    border: 1px solid #d7e2e8;
    border-radius: 4px;
  }}
  .cap {{
    font-size: 8pt;
    color: #546979;
    margin-top: 3px;
    text-align: center;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.3pt;
    background: #eff4f7;
    padding: 0.5px 4px;
    border-radius: 3px;
  }}
  .hero code {{
    background: rgba(255, 255, 255, 0.16);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.25);
  }}
</style>
</head>
<body>

<div class="hero">
  <div class="hero-tag">阶段工作实录汇报 · 少术语直观版</div>
  <h1>All-in-One 图像复原实验：我具体干了哪些实事</h1>
  <div class="hero-meta">
    <b>一句话讲清这个项目</b>：用<b>同一个 AI 修图模型（PromptIR）</b>，在不提前告诉它照片坏在哪里的前提下，让它自己判断是“有噪点、下雨、起雾、拍糊了还是太暗”，自动把图修清楚。<br/>
    <b>我的硬件与代码链接</b>：个人笔记本无英伟达独显（全靠 CPU 硬算完成） ｜ 代码仓库：<a href="https://github.com/RobertYoung446/all-in-one-image-restoration-onboarding">https://github.com/RobertYoung446/all-in-one-image-restoration-onboarding</a>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-num">18,800+ 张</div>
    <div class="kpi-lbl">写程序逐张检查的图片<br/>清掉杂图与重复“泄题”图</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">60+ 个脚本</div>
    <div class="kpi-lbl">自己编写的适配与核验工具<br/>含随时可暂停的中文窗口</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">127,059 步</div>
    <div class="kpi-lbl">本机从零训练了 5 个完整模型<br/>CPU 纯算力累计超 115 小时</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">7,346 张次</div>
    <div class="kpi-lbl">逐张修图、算分并存盘核对<br/>手册必做与扩展项全部跑完</div>
  </div>
</div>

<h2>一、先交总账：对照《生产实习指导手册》，我完成了什么？</h2>
<p>
  最大的现实困难是<b>我手头电脑没有独立显卡，而原作者开源的代码绑死了 Linux 多显卡服务器，直接下载下来根本跑不动</b>。为了不敷衍、也不把原模型“阉割缩水”（完整保留了原模型全部 <code>3,559 万</code>个参数），我自己写适配代码和断点续跑工具，把手册里要求的<b>所有必做任务和两项扩展任务全部跑完了完整数据</b>：
</p>

<table>
  <thead>
    <tr>
      <th style="width:27%">指导手册要求做的事</th>
      <th style="width:12%">完成情况</th>
      <th style="width:61%">我实际干了什么</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>1. 用 Anaconda 配独立环境，学 PyTorch 基础</b></td>
      <td class="c"><span class="badge">全部做完</span></td>
      <td>按手册要求安装了官方正版 Anaconda，建好独立 Python 3.10 环境；自己动手写了基础张量运算、微型训练循环和图像算分自检代码，全部跑通。</td>
    </tr>
    <tr>
      <td><b>2. 下载去噪/去雨/去雾数据，改通读图路径</b></td>
      <td class="c"><span class="badge">全部做完</span></td>
      <td>集齐全部数据集（含 6,000 对去雾图，其中室外图 3,000 对）；修了原代码找不到文件、格式配不上等 bug，还查出并剔除了 75 张“训练与考试重复”的图片。</td>
    </tr>
    <tr>
      <td><b>3. 测官方现成模型核对论文分数，并自己训练模型</b></td>
      <td class="c"><span class="badge">全部做完</span></td>
      <td>用原作者现成模型跑完 <b>804 张</b>测试图，去噪和去雾分数与官方公布数字相差不到 0.02 分；自己从零训练了 <b>5 个完整模型</b>，全程记录误差曲线与对比图。</td>
    </tr>
    <tr>
      <td><b>4. 做对比实验：改改“提示模块”位置看效果变化</b></td>
      <td class="c"><span class="badge">全部做完</span></td>
      <td>控制其他条件完全一样，从零训练了 <b>A（3 层提示全开）、B（只开深层）、C（只开浅层）</b> 各 2 万步（共跑 55.8 小时、测 2,412 张次），摸清了不同任务对位置的喜好。</td>
    </tr>
    <tr>
      <td><b>5. 尝试“五任务”和“11 类混合坏天气”训练测试</b></td>
      <td class="c"><span class="badge">超额做完</span></td>
      <td>没有只拿几张小图走过场，而是把完整 <b>11 种混合坏天气（测 2,200 张次）</b> 和 <b>五项全能任务（测 1,930 张次）</b> 全套练完测完，还揪出了去模糊掉分的病根。</td>
    </tr>
    <tr>
      <td><b>6. （可选）尝试改网络或训练目标提升效果</b></td>
      <td class="c"><span class="badge-next">方案已定好</span></td>
      <td>已经把五任务里 1,111 张去模糊图片逐张排查完，找准了掉分原因并定好了下一步搬上云端显卡的改进方案，绝不在测试集上违规瞎调参数。</td>
    </tr>
  </tbody>
</table>

<h2>二、第 1～2 件事：把跑不通的代码改通，给几万张图片“大扫除”</h2>
<ul>
  <li><b>解决无显卡与代码报错，做出“随时能暂停存盘”的中文窗口</b>：原作者代码硬性要求独立显卡，还写错了一个去噪清单文件名（<code>denoise_airnet.txt</code>）。我不去破坏原模型的核心文件，而是在外面自己写了 <b>60 多个配套脚本</b>。考虑到笔记本 CPU 练一个模型要连续跑二三十个小时，中途免不了关机或被 Windows 锁文件报错，我专门加了防冲突存盘机制和一个<b>带中文按钮的进度窗口</b>——随时点“保存并暂停”就能稳稳存档退出，下次点“继续”接着往下算，一分钟都不白费。</li>
  <li><b>校准“算分尺子”</b>：因为我装的软件版本比原作者几年前写论文时新，我专门把当年老版本的算分源码找出来，和现在的新代码在 30 组真实图片上逐个像素核对，确认两边算出来的分数<b>误差是 0.0</b>，保证打分绝对公平。</li>
  <li><b>给数据集做“防作弊大扫除”</b>：没有直接把下载的图片塞进模型，而是写脚本把几万张图全查了一遍——① 清掉了去雨文件夹里混着的黑白“雨丝遮罩图”，配齐了去雾集里一边是 JPG、一边是 PNG 的图片；② <b>严查“平时练习题”和“期末考试题”撞车</b>：逐张比对画面像素，真在去噪训练集里揪出了 <b>75 张</b>和考试/验证集一模一样的图并剔除；把低光集和混合天气集里“同一张底图生成的多张变体”整组锁死在同一边；把运动模糊视频按整段录像切分。最终所有实验<b>跨集重复图片数为 0</b>，成绩单里没有任何水分。</li>
</ul>

<h2>三、第 3 件事：用 804 张图测试原作者现成模型，验证流程准不准</h2>
<div class="callout">
  <b>怎么看报告里的分数？</b> 表格里的<b>清晰度得分（PSNR，单位分）</b>和<b>结构还原度（SSIM，满分 1.0）</b>都是<b>数字越大代表修得越干净、越接近清晰原图</b>。每提高 1 分，肉眼就能看出噪点或雾气明显变少。
</div>

<table>
  <thead>
    <tr>
      <th style="width:24%">测试任务</th>
      <th style="width:10%">测试张数</th>
      <th style="width:20%">原作者公布的参考分</th>
      <th style="width:20%">我电脑实测出来的分数</th>
      <th style="width:11%">差了多少</th>
      <th style="width:15%">核对结论</th>
    </tr>
  </thead>
  <tbody>
    {''.join(pt_trs)}
  </tbody>
</table>
<p>
  <b>这步说明了什么</b>：去噪和去雾总共 704 张图测下来，跟原作者公布的数字只差不到 <code>0.02</code> 分，证明我搭的读图和算分流程完全准确。去雨测出来高了 <code>1.07</code> 分，我去翻了原作者的 GitHub 讨论区（第 35 号帖子），发现国外其他研究者用原作者放出的同一个模型文件测出来也是 <code>37.44</code> 分左右——所以我老老实实原样记录，绝不人为改数据去硬凑旧表格。
</p>
<div class="fig-block">
  <img src="{fig_uri('01_预训练论文与实测对比.png')}" alt="预训练论文与实测对比" style="max-height:195px"/>
  <div class="cap">图 1：原作者现成模型——官方公布参考分与我电脑上 804 张图实测分数的对比</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('02_预训练去雨代表样例.png')}" alt="预训练去雨代表样例" style="max-height:175px"/>
  <div class="cap">图 2：用原作者现成模型跑出来的去雨效果（左：带雨丝输入图，中：模型修完的效果，右：清晰原图）</div>
</div>

<h2>四、第 4 件事：自己从零练 A/B/C 三个模型，看“提示装哪一层最管用”</h2>
<p>
  这个模型之所以能“一个模型修多种毛病”，是因为它在修图阶段装了 <b>深层、中层、浅层 3 个“提示模块”</b>（深层主要看整体大轮廓，浅层最靠近输出画面、主要管局部细节和颜色）。为了搞清哪一层最关键，我在电脑上<b>从零开始</b>练了三个模型各 <b>20,000 步</b>（共跑了 55.8 小时纯计算），除了提示开关位置不同，用的图片顺序和训练步调控制得一模一样，最后都在同样的 804 张图上考试：
</p>
<table>
  <thead>
    <tr>
      <th style="width:22%">测试项目 (张数)</th>
      <th style="width:14%">修之前清晰度</th>
      <th style="width:15%">A (3层全开)</th>
      <th style="width:18%">B (只开深层)</th>
      <th style="width:18%">C (只开浅层)</th>
      <th style="width:13%">谁表现最好？</th>
    </tr>
  </thead>
  <tbody>
    {''.join(abc_trs)}
  </tbody>
</table>
<p>
  <b>跑出来的实在规律</b>（注：这是本机 CPU 小批量练 2 万步的公平对比基线，用来比 A/B/C 高低）：并不是提示开得越多就通通第一，<b>不同毛病需要不同位置的提示</b>——<b>去雾最依赖靠近输出的“浅层提示”</b>（只开深层 B 组去雾大跌 1.01 分，只开浅层 C 组反而比全开高 0.24 分，因为浅层直接校正雾天发白偏色最直接）；而<b>去雨只开深层最好</b>，<b>满屏雪花的重度噪点则是 3 层全开最稳</b>。
</p>
<div class="fig-block">
  <img src="{fig_uri('03_ABC提示层消融差值.png')}" alt="ABC提示层消融差值" style="max-height:195px"/>
  <div class="cap">图 3：A（全开）、B（只开深层）、C（只开浅层）三个模型在五项考试上的得分高低对比</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('04_ABC去雾同图对比.png')}" alt="ABC去雾同图对比" style="max-height:190px"/>
  <div class="cap">图 4：同一张浓雾照片上 A、B、C 三个模型的修图效果对比（只开深层的 B 组残余雾气更重，只开浅层 C 组更通透）</div>
</div>

<h2>五、第 5 件事：挑战 11 种“雨雪雾暗”混合坏天气，一模型全包</h2>
<p>
  现实拍照经常几种坏天气撞在一起（比如“晚上天黑 + 起雾 + 下雪”）。我下载了完整的 CDD-11 数据集（包含暗光、雾、雨、雪及两两组合、三重叠加共 <b>11 种天气</b>），从零训练了 <b>37,059 步</b>（CPU 纯算力 33.4 小时），再对 <b>2,200 张测试图</b>逐张打分：
</p>
<table>
  <thead>
    <tr>
      <th style="width:22%">坏天气类型</th>
      <th style="width:12%">测试张数</th>
      <th style="width:16%">修之前清晰度</th>
      <th style="width:16%">修之后清晰度</th>
      <th style="width:17%">提高了多少</th>
      <th style="width:17%">照片变好比例</th>
    </tr>
  </thead>
  <tbody>
    {''.join(cdd_trs)}
  </tbody>
</table>
<p>
  <b>实测收获</b>：不给任何天气提示，同一个模型把<b>全部 11 种坏天气都修得比原图明显更清楚</b>（平均大涨 <code>+6.28 分</code>，96.7% 的图都变好）。同时也看清了瓶颈：单一毛病最好修（暗光大涨 12.23 分），三种毛病叠一起（暗光+雾+雪，修完 19.87 分）依然是最难啃的硬骨头。
</p>
<div class="fig-block">
  <img src="{fig_uri('05_CDD十一类输入与复原.png')}" alt="CDD十一类输入与复原" style="max-height:200px"/>
  <div class="cap">图 5：11 种单一及混合坏天气——修之前与模型修之后的清晰度分数对比（11 类全部明显提升）</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('06_CDD低光加雾加雪对比.png')}" alt="CDD低光加雾加雪对比" style="max-height:175px"/>
  <div class="cap">图 6：最难的“暗光 + 起雾 + 下雪”三重坏天气修图前后对比（清晰度提升 +5.43 分）</div>
</div>

<h2>六、第 6 件事：扩充到“五项全能”，并从 1,111 张图里揪出“去模糊掉分”的病根</h2>
<p>
  最后我在“去噪、去雨、去雾”基础上，又加进了完整的<b>运动去模糊（GoPro 手抖/晃动模糊）</b>和<b>夜景极暗提亮（LOLv1）</b>，让同一个模型轮流学 5 种本领，从零训练 <b>30,000 步</b>（CPU 纯算力 26.5 小时），测完 <b>1,930 张图</b>：
</p>
<table>
  <thead>
    <tr>
      <th style="width:27%">测试项目</th>
      <th style="width:10%">张数</th>
      <th style="width:14%">修之前</th>
      <th style="width:14%">修之后</th>
      <th style="width:14%">涨跌分数</th>
      <th style="width:21%">真实变好比例</th>
    </tr>
  </thead>
  <tbody>
    {''.join(five_trs)}
  </tbody>
</table>
<ul>
  <li><b>没有掩盖问题，而是把 1,111 张去模糊照片逐张拆开查清了原因</b>：前四项任务（去噪、去雨、去雾、夜景提亮暴涨 12.61 分）全都大幅变好，唯独<b>运动去模糊平均微掉了 0.12 分</b>。我写脚本把这 1,111 张图的成绩全拉出来看（见图 8），发现<b>其实 62.7%（697 张）修完是变清楚了的</b>！平均分被拉成负数，是因为有少数几段晃动极其剧烈的连拍视频（比如编号 <code>GOPR0396_11_00</code> 那 100 张图张张掉分，最惨一张掉了 5.22 分）拖了后腿。</li>
  <li><b>找到了背后的实在原因</b>：① GoPro 原图是高清大图（1280×720），但笔记本训练为了省内存，每次只切指甲盖大的一小块（128×128）给模型看，遇到大幅度晃动重影时<b>“视野太窄”看不全晃动轨迹</b>；② 一个模型同时学 5 种差别很大的手艺，每种只单张练了 6,000 步，精力被分摊了（在同样的 804 张老三样测试图上，五任务模型也比专练三任务的 A 组低了 0.56～1.10 分）。</li>
</ul>
<div class="fig-block">
  <img src="{fig_uri('07_五任务输入与复原.png')}" alt="五任务输入与复原" style="max-height:190px"/>
  <div class="cap">图 7：五项全能模型在 7 组测试上的修图前后分数对比</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('09_GoPro逐帧与序列诊断.png')}" alt="GoPro逐帧与序列诊断" style="max-height:200px"/>
  <div class="cap">图 8：把 1,111 张去模糊测试图逐张拆开排查——超六成照片变清楚，少数剧烈晃动连拍片段集中拉低了平均分</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('11_五任务去模糊最大退步对比.png')}" alt="五任务去模糊最大退步对比" style="max-height:165px"/>
  <div class="cap">图 9：揪出来的最差一张剧烈运动模糊失败案例对比（小切块训练视野不够，没能把大幅度重影收干净）</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('10_训练损失与验证轨迹_损失.png')}" alt="训练损失轨迹" style="max-height:190px"/>
  <div class="cap">图 10：我从零训练的全部 5 个模型（共 127,059 步）训练误差一路平稳下降的真实记录</div>
</div>

<h2>七、目前还差什么 &amp; 下一步打算怎么干？</h2>
<ul>
  <li><b>实话实说目前的不足</b>：以上 5 个自训练模型都是用我个人笔记本 CPU“每次看 1 张小切块、跑 2万～3.7万步”算出来的。它把<b>整个实验流程、公平对比规律和问题排查</b>都扎扎实实做完了，但受限于笔记本算力，模型还没练到原论文多张大显卡跑出来的最高画质上限。</li>
  <li><b>下一步的明确打算</b>：① <b>搬上云端显卡（GPU）放大训练规模</b>（代码的一键切换路径接口我已经写好）；② <b>专门补齐“运动去模糊”短板</b>：绝不在考试题上乱调参数，先在预留的验证图上测试，每次只改一个地方做对比——比如<b>把训练切块从 128 放大到 256（拓宽视野看清晃动轨迹）</b>，或者加上<b>专门盯紧边缘线条的训练目标</b>，把这块短板稳稳补上；③ 把同领域几篇核心论文整理成对比笔记，为课题组后续研究打好基础。</li>
</ul>

</body>
</html>
"""


def render_pdf_via_edge(html_content: str, pdf_path: Path):
    edge_bin = find_edge_binary()
    if pdf_path.exists():
        pdf_path.unlink()
    with tempfile.TemporaryDirectory(prefix="ir_plain_pdf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_file = tmp_root / "report_plain.html"
        profile_dir = tmp_root / "edge_profile"
        html_file.write_text(html_content, encoding="utf-8")
        cmd = [
            str(edge_bin),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--allow-file-access-from-files",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_file.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if not pdf_path.is_file() or pdf_path.stat().st_size < 100_000:
            raise RuntimeError(
                f"大白话版 PDF 渲染失败 (exit={proc.returncode}): stdout={proc.stdout[-500:]} stderr={proc.stderr[-500:]}"
            )


def verify_markdown_links(md_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    checked = 0
    for raw_target in re.compile(r"!?\[[^\]]*\]\(([^)]+)\)").findall(text):
        target = raw_target.strip().split()[0]
        if target.startswith(("http://", "https://", "mailto:", "#", "file://")):
            continue
        clean_rel = unquote(target.split("#")[0])
        if not clean_rel:
            continue
        resolved = (md_path.parent / clean_rel).resolve()
        assert resolved.exists(), f"{md_path.name} 存在无效相对链接: {raw_target} -> {resolved}"
        checked += 1
    return checked


def main():
    pretrain_rows, summary_rows = load_verified_metrics()
    html_content = build_plain_html(pretrain_rows, summary_rows)
    pdf_path = OUT_DIR / "阶段工作总结报告_大白话版.pdf"
    render_pdf_via_edge(html_content, pdf_path)

    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-") and b"%%EOF" in raw[-2048:]
    pages = len(re.findall(rb"/Type\s*/Page\b", raw))
    assert 4 <= pages <= 12, f"PDF 页数异常: {pages}"
    links_checked = verify_markdown_links(OUT_DIR / "阶段工作总结报告_大白话版.md")

    result = {
        "状态": "PASS",
        "PDF路径": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
        "PDF字节": pdf_path.stat().st_size,
        "PDF页数": pages,
        "PDF_SHA256": sha256_file(pdf_path),
        "大白话MD相对链接核验数": links_checked,
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
