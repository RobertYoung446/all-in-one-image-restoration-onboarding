# -*- coding: utf-8 -*-
"""从已核验的原始 CSV 与代表性图表生成 A4 纵向《阶段工作总结报告.pdf》，并执行全链路链接与文件完整性自检。"""

from html import escape
from pathlib import Path
from urllib.parse import unquote
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile

from PIL import Image as PILImage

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
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError("未找到本机 Microsoft Edge / Chrome 以执行无头 A4 PDF 渲染")


def prepare_figures() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mapping = {
        "01_预训练论文与实测对比.png": PRETRAIN_DIR / "论文与实测对比.png",
        "02_预训练去雨代表样例.png": PRETRAIN_DIR / "汇报对比图" / "去雨_Rain100L" / "0205_rain-001.png",
        "03_ABC提示层消融差值.png": REPORT_1025 / "高清图表" / "01_ABC提示层消融差值.png",
        "04_ABC去雾同图对比.png": REPORT_1025 / "复原图对比" / "ABC去雾低分同图对比.png",
        "05_CDD十一类输入与复原.png": REPORT_1025 / "高清图表" / "02_CDD十一类输入与复原.png",
        "06_CDD低光加雾加雪对比.png": REPORT_1025 / "复原图对比" / "CDD_低光加雾加雪_中位提升样例_对比.png",
        "07_五任务输入与复原.png": REPORT_1025 / "高清图表" / "03_五任务输入与复原.png",
        "08_五任务与三任务A共同对照.png": REPORT_1025 / "高清图表" / "04_五任务与三任务A共同测试对照.png",
        "09_GoPro逐帧与序列诊断.png": REPORT_1025 / "高清图表" / "05_GoPro逐帧与序列诊断.png",
        "10_训练损失与验证轨迹_损失.png": REPORT_1025 / "高清图表" / "07_训练损失轨迹.png",
        "11_五任务去模糊最大退步对比.png": REPORT_1025 / "复原图对比" / "五任务_去模糊_最大退步样例_对比.png",
    }
    records = {}
    for dst_name, src_path in mapping.items():
        if not src_path.is_file():
            raise FileNotFoundError(f"缺少源配图: {src_path}")
        dst_path = FIG_DIR / dst_name
        shutil.copy2(src_path, dst_path)
        src_sha = sha256_file(src_path)
        dst_sha = sha256_file(dst_path)
        assert src_sha == dst_sha, f"配图复制后 SHA256 不一致: {dst_name}"
        with PILImage.open(dst_path) as im:
            w, h = im.size
        assert w > 0 and h > 0
        records[dst_name] = {
            "源路径": str(src_path),
            "尺寸": [w, h],
            "字节": dst_path.stat().st_size,
            "SHA256": dst_sha,
        }
    return records


def load_verified_metrics():
    pretrain_csv = PRETRAIN_DIR / "论文对照.csv"
    summary_csv = REPORT_1025 / "数据与证据" / "综合指标汇总.csv"
    with pretrain_csv.open(encoding="utf-8-sig") as f:
        pretrain_rows = list(csv.DictReader(f))
    with summary_csv.open(encoding="utf-8-sig") as f:
        summary_rows = list(csv.DictReader(f))

    assert len(pretrain_rows) == 5, f"预训练对照行数异常: {len(pretrain_rows)}"
    assert sum(int(r["样本数"]) for r in pretrain_rows) == 804
    assert len(summary_rows) == 33, f"综合指标汇总行数异常: {len(summary_rows)}"
    assert sum(int(r["样本数"]) for r in summary_rows) == 6542
    return pretrain_rows, summary_rows


def build_print_html(pretrain_rows, summary_rows) -> str:
    name_map = {
        "去噪_σ15": "去噪 CBSD68 (σ=15)",
        "去噪_σ25": "去噪 CBSD68 (σ=25)",
        "去噪_σ50": "去噪 CBSD68 (σ=50)",
        "去雨_Rain100L": "去雨 Rain100L",
        "去雾_SOTS户外": "去雾 SOTS 户外",
        "去模糊": "去模糊 GoPro",
        "低光增强": "低光增强 LOLv1",
    }

    def fig_uri(fname: str) -> str:
        return (FIG_DIR / fname).resolve().as_uri()

    # Pretrained rows HTML
    pt_trs = []
    for r in pretrain_rows:
        p_own, p_ref, p_diff = float(r["本机PSNR"]), float(r["论文PSNR"]), float(r["PSNR差值"])
        s_own, s_ref, s_diff = float(r["本机SSIM"]), float(r["论文SSIM"]), float(r["SSIM差值"])
        pt_trs.append(
            f"<tr>"
            f"<td>{escape(name_map.get(r['组别'], r['组别']))}</td>"
            f"<td class='c'>{escape(r['样本数'])}</td>"
            f"<td class='c'>{p_ref:.2f} / {s_ref:.3f}</td>"
            f"<td class='c'><b>{p_own:.4f} / {s_own:.4f}</b></td>"
            f"<td class='r'>{p_diff:+.4f} dB</td>"
            f"<td class='r'>{s_diff:+.4f}</td>"
            f"</tr>"
        )

    by_exp = {}
    for r in summary_rows:
        by_exp.setdefault(r["实验"], {})[r["评价组"]] = r

    # ABC rows HTML
    abc_groups = ["去噪_σ15", "去噪_σ25", "去噪_σ50", "去雨_Rain100L", "去雾_SOTS户外"]
    abc_trs = []
    for g in abc_groups:
        ra, rb, rc = by_exp["A"][g], by_exp["B"][g], by_exp["C"][g]
        pa, pb, pc = float(ra["复原PSNR"]), float(rb["复原PSNR"]), float(rc["复原PSNR"])
        sa, sb, sc = float(ra["复原SSIM"]), float(rb["复原SSIM"]), float(rc["复原SSIM"])
        pin, sin = float(ra["输入PSNR"]), float(ra["输入SSIM"])
        best = "A" if pa >= max(pb, pc) else ("B" if pb >= pc else "C")
        fa = f"<b>{pa:.4f} / {sa:.4f}</b>" if best == "A" else f"{pa:.4f} / {sa:.4f}"
        fb = f"<b>{pb:.4f}</b> ({pb-pa:+.4f})" if best == "B" else f"{pb:.4f} ({pb-pa:+.4f})"
        fc = f"<b>{pc:.4f}</b> ({pc-pa:+.4f})" if best == "C" else f"{pc:.4f} ({pc-pa:+.4f})"
        abc_trs.append(
            f"<tr>"
            f"<td>{escape(name_map[g])} ({escape(ra['样本数'])})</td>"
            f"<td class='c'>{pin:.2f} / {sin:.4f}</td>"
            f"<td class='c'>{fa}</td>"
            f"<td class='c'>{fb}</td>"
            f"<td class='c'>{fc}</td>"
            f"<td class='c badge-td'><b>{best}</b></td>"
            f"</tr>"
        )

    # CDD rows HTML
    cdd_rows = [r for r in summary_rows if r["实验"] == "CDD"]
    cdd_trs = []
    for r in cdd_rows:
        cdd_trs.append(
            f"<tr>"
            f"<td>{escape(r['评价组'])}</td>"
            f"<td class='c'>{escape(r['样本数'])}</td>"
            f"<td class='r'>{float(r['输入PSNR']):.4f}</td>"
            f"<td class='r'><b>{float(r['复原PSNR']):.4f}</b></td>"
            f"<td class='r'>{float(r['PSNR提升']):+.4f} dB</td>"
            f"<td class='r'>{float(r['输入SSIM']):.4f}</td>"
            f"<td class='r'><b>{float(r['复原SSIM']):.4f}</b></td>"
            f"<td class='r'>{float(r['PSNR改善比例'])*100:.1f}%</td>"
            f"</tr>"
        )
    avg_in_p = sum(float(r["输入PSNR"]) for r in cdd_rows) / len(cdd_rows)
    avg_out_p = sum(float(r["复原PSNR"]) for r in cdd_rows) / len(cdd_rows)
    avg_in_s = sum(float(r["输入SSIM"]) for r in cdd_rows) / len(cdd_rows)
    avg_out_s = sum(float(r["复原SSIM"]) for r in cdd_rows) / len(cdd_rows)
    avg_imp = sum(float(r["PSNR改善比例"]) for r in cdd_rows) / len(cdd_rows)
    cdd_trs.append(
        f"<tr class='sum-row'>"
        f"<td><b>11 类等权平均</b></td>"
        f"<td class='c'><b>2,200</b></td>"
        f"<td class='r'><b>{avg_in_p:.4f}</b></td>"
        f"<td class='r'><b>{avg_out_p:.4f}</b></td>"
        f"<td class='r'><b>{avg_out_p - avg_in_p:+.4f} dB</b></td>"
        f"<td class='r'><b>{avg_in_s:.4f}</b></td>"
        f"<td class='r'><b>{avg_out_s:.4f}</b></td>"
        f"<td class='r'><b>{avg_imp*100:.1f}%</b></td>"
        f"</tr>"
    )

    # Five-task rows HTML
    five_rows = [r for r in summary_rows if r["实验"] == "五任务"]
    five_trs = []
    for r in five_rows:
        g = r["评价组"]
        p_out, p_in = float(r["复原PSNR"]), float(r["输入PSNR"])
        s_out, s_in = float(r["复原SSIM"]), float(r["输入SSIM"])
        dp = float(r["PSNR提升"])
        vs_a = f"{p_out - float(by_exp['A'][g]['复原PSNR']):+.4f} dB" if g in by_exp["A"] else "—（扩展任务）"
        dp_cls = "neg" if dp < 0 else "pos"
        five_trs.append(
            f"<tr>"
            f"<td>{escape(name_map.get(g, g))}</td>"
            f"<td class='c'>{escape(r['样本数'])}</td>"
            f"<td class='c'>{p_in:.2f} / {s_in:.4f}</td>"
            f"<td class='c'><b>{p_out:.4f} / {s_out:.4f}</b></td>"
            f"<td class='r {dp_cls}'><b>{dp:+.4f} dB</b></td>"
            f"<td class='r'>{float(r['PSNR改善比例'])*100:.1f}%</td>"
            f"<td class='c'>{escape(vs_a)}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>All-in-One 一体化图像复原实验：阶段工作总结报告</title>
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
      content: "All-in-One 一体化图像复原实验工作总结";
      font-family: "Microsoft YaHei", "SimHei", sans-serif;
      font-size: 7.8pt;
      color: #5b7080;
    }}
    @bottom-left {{
      content: "PromptIR (35.59M) 预训练复现 · ABC 消融 · CDD-11 混合退化 · 五任务诊断";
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
    font-size: 9.2pt;
    line-height: 1.56;
    color: #162b3c;
    background: #ffffff;
  }}
  .hero {{
    background: linear-gradient(135deg, #163247 0%, #1d465e 100%);
    color: #ffffff;
    padding: 15px 18px 13px 18px;
    border-radius: 7px;
    margin-bottom: 10px;
  }}
  .hero-tag {{
    font-size: 8pt;
    letter-spacing: 0.8px;
    color: #8fd3d6;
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
    font-size: 8.3pt;
    line-height: 1.5;
    color: #d6e6ef;
  }}
  .hero-meta a {{ color: #9be7ea; text-decoration: none; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-bottom: 12px;
    break-inside: avoid;
  }}
  .kpi-card {{
    background: #f4f8fa;
    border: 1px solid #d1dfe6;
    border-top: 3px solid #147478;
    border-radius: 5px;
    padding: 7px 8px;
    text-align: center;
  }}
  .kpi-num {{ font-size: 13.5pt; font-weight: 700; color: #147478; line-height: 1.25; }}
  .kpi-lbl {{ font-size: 7.6pt; color: #526777; line-height: 1.35; margin-top: 2px; }}
  h2 {{
    font-size: 12.2pt;
    color: #163247;
    background: #f1f6f8;
    border-left: 4px solid #147478;
    padding: 4px 10px;
    margin: 13px 0 7px 0;
    break-after: avoid;
  }}
  h3 {{
    font-size: 10.2pt;
    color: #147478;
    margin: 10px 0 5px 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 6px 0; text-align: justify; }}
  ul {{ margin: 3px 0 7px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3.5px; text-align: justify; }}
  .callout {{
    background: #eef7f7;
    border: 1px solid #b7d8da;
    border-left: 3.5px solid #147478;
    border-radius: 4px;
    padding: 7px 10px;
    font-size: 8.6pt;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 8px 0;
    font-size: 8.1pt;
  }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
  th {{
    background: #e4eff3;
    color: #163247;
    font-weight: 700;
    padding: 5px 5px;
    border-top: 1.3px solid #163247;
    border-bottom: 1px solid #163247;
    text-align: center;
  }}
  td {{
    padding: 4.2px 5px;
    border-bottom: 0.6px solid #d4e0e6;
    vertical-align: middle;
  }}
  tbody tr:nth-child(even) {{ background: #f8fbfc; }}
  tbody tr:last-child td {{ border-bottom: 1.3px solid #163247; }}
  .sum-row td {{ background: #eaf3f5 !important; border-top: 0.9px solid #163247; }}
  .c {{ text-align: center; }}
  .r {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block;
    background: #e1f3f2;
    color: #0e6568;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 10px;
    font-size: 7.6pt;
  }}
  .badge-plan {{
    display: inline-block;
    background: #eef2f6;
    color: #3f586c;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 10px;
    font-size: 7.6pt;
  }}
  .badge-td {{ color: #147478; }}
  .pos {{ color: #0f6e58; }}
  .neg {{ color: #b83b2b; }}
  .fig-block {{
    margin: 7px 0 9px 0;
    text-align: center;
    break-inside: avoid;
  }}
  .fig-block img {{
    max-width: 98%;
    max-height: 225px;
    width: auto;
    height: auto;
    border: 1px solid #d8e3e8;
    border-radius: 4px;
  }}
  .fig-two {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 6px 0 9px 0;
    break-inside: avoid;
  }}
  .fig-two .cell {{ text-align: center; }}
  .fig-two img {{
    width: 100%;
    max-height: 175px;
    object-fit: contain;
    border: 1px solid #d8e3e8;
    border-radius: 4px;
  }}
  .cap {{
    font-size: 7.9pt;
    color: #576c7c;
    margin-top: 3px;
    text-align: center;
  }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt;
    background: #f0f4f7;
    padding: 0.5px 3.5px;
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
  <div class="hero-tag">STAGE WORK SUMMARY REPORT · 阶段工作总结汇报</div>
  <h1>All-in-One 一体化图像复原实验：阶段工作总结报告</h1>
  <div class="hero-meta">
    <b>对标要求</b>：《2026 年 MC2 实验室生产实习指导手册》任务三 &amp; 徐迈老师课题组阶段科研训练<br/>
    <b>模型与环境</b>：官方完整 <code>PromptIR (NeurIPS 2023, 35,592,263 参数)</code> ｜ 本机无独显 CPU（Ryzen 7 8845H / 28GB）｜ 独立 Anaconda <code>Python 3.10.21</code><br/>
    <b>GitHub 公开仓库主页</b>：<a href="https://github.com/RobertYoung446/all-in-one-image-restoration-onboarding">https://github.com/RobertYoung446/all-in-one-image-restoration-onboarding</a>
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi-card">
    <div class="kpi-num">804 次</div>
    <div class="kpi-lbl">官方预训练全集复现<br/>去噪/去雾偏差 ≤ 0.016 dB</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">5 组 · 127,059 步</div>
    <div class="kpi-lbl">完整模型本机从零训练<br/>ABC消融 + CDD-11 + 五任务</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">6,542 次</div>
    <div class="kpi-lbl">自训练模型整图正式评价<br/>均归档 float32 与 SHA256</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-num">0 跨集泄漏</div>
    <div class="kpi-lbl">18,812+ 文件像素哈希核验<br/>训练/验证/测试严格隔离</div>
  </div>
</div>

<h2>一、执行摘要与指导手册完成度总览</h2>
<p>
  本阶段围绕 <b>All-in-One 盲图像复原（AiOIR）</b> 任务，在无本地 NVIDIA 独显的硬件约束下，不缩减官方网络任何通道与层数（完整保留 <code>35.59M</code> 参数），从零构建了支持断点安全暂停续训、像素级跨集合防数据泄漏核验、逐图 <code>float32</code> 无损落盘与 SHA256 全链路校验的实验体系。目前已 <b>100% 完成《生产实习指导手册》任务三全部必做要求</b>，并将“五任务”与“CDD-11 混合退化”从初步尝试推进至全量数据集从零训练与全集整图评价闭环（累计 <b>7,346 次</b>整图评价），同时对五任务中 GoPro 去模糊长尾退步序列完成了定量诊断。
</p>

<table>
  <thead>
    <tr>
      <th style="width:24%">指导手册要求条目</th>
      <th style="width:12%">完成状态</th>
      <th style="width:64%">实际落地标准与核心证据</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>1. Anaconda 环境配置</b><br/>创建独立环境并掌握 PyTorch</td>
      <td class="c"><span class="badge">已完成 100%</span></td>
      <td>独立安装官方 <code>Anaconda3-2026.07-1</code>（核验安装包 SHA256 与数字签名），离线构建 <code>promptir310</code> 独立环境；完成 Tensor/Autograd/Module/训练循环与图像无损往返指标自检。</td>
    </tr>
    <tr>
      <td><b>2. 三任务数据与路径适配</b><br/>去噪/去雨/去雾（OTS≥3000）</td>
      <td class="c"><span class="badge">已完成 100%</span></td>
      <td>非侵入式适配中文资源目录与显式配对清单；全像素解码核验 <code>18,812</code> 个唯一图像文件，主动剔除 BSD400 跨集重复 75 张实现 GT 零泄漏；训练 100% 覆盖去噪 5,052 张、去雨 192 对、去雾 6,000 对（含 3,000 OTS）。</td>
    </tr>
    <tr>
      <td><b>3. 预训练复现与自行训练</b><br/>复现 PSNR/SSIM 并自行训练</td>
      <td class="c"><span class="badge">已完成 100%</span></td>
      <td>完成官方预训练权重 <b>804 次</b>全集整图复现与历史版本接口零误差等价核验；完成本机 <b>5 组从零训练（共 127,059 步）</b>，全量归档权重、连续损失日志、独立验证曲线与复原对比图。</td>
    </tr>
    <tr>
      <td><b>4. Prompt 注入层级消融</b><br/>修改解码器提示块注入设置</td>
      <td class="c"><span class="badge">已完成 100%</span></td>
      <td>严格固定初始化种子、20,000 步采样序列与学习率，完成 <b>A（全三层）/ B（仅深层）/ C（仅浅层）</b> 训练及各 804 次同协议整图评价，揭示不同退化任务对提示空间尺度的差异化依赖。</td>
    </tr>
    <tr>
      <td><b>5. 五任务与 CDD-11 尝试</b><br/>多任务与混合退化训练推理</td>
      <td class="c"><span class="badge">超额完成</span></td>
      <td>在早期 30/33 步流程跑通基础上，完整跑完官方 <b>CDD-11</b>（37,059 步 / 2,200 次评价，11 类全提升）与 <b>五任务</b>（纳入完整 GoPro+LOLv1，30,000 步 / 1,930 次评价及序列级失败诊断）。</td>
    </tr>
    <tr>
      <td><b>6. 网络优化探索（可选）</b><br/>尝试修改损失或架构提升效果</td>
      <td class="c"><span class="badge-plan">方案就绪</span></td>
      <td>已基于五任务去模糊序列退步诊断完成归因与单变量受控对照方案（独立验证集复查 + 频域 FFT 损失 / 增大训练图块感受野），待迁移云端 GPU 执行，严守不在测试集上违规调参。</td>
    </tr>
  </tbody>
</table>

<h2>二、实验工程基建、源码剖析与数据零泄漏治理</h2>
<h3>2.1 PromptIR 三级提示架构梳理与 7 项非侵入式工程适配</h3>
<ul>
  <li><b>源码级数据流追踪</b>：基于上游官方仓库（commit <code>106159a</code>，<code>net/model.py</code>），完整 <code>PromptIR(decoder=True)</code> 经三级下采样编码（通道 <code>48 → 96 → 192</code>）进入 <code>H/8 × W/8</code>、384 通道 <code>latent</code> 层；解码端依次在 <b>深层 <code>prompt3</code></b>（<code>H/8</code>，<code>320+384 → 192</code>）、<b>中层 <code>prompt2</code></b>（<code>H/4</code>，<code>128+192 → 192</code>）、<b>浅层 <code>prompt1</code></b>（<code>H/2</code>，<code>64+96 → 96</code>）注入退化上下文。每个提示生成模块先对输入特征做全局空间平均与线性 Softmax 加权组合 <b>5 个可学习提示模板</b>，插值卷积后与主干特征拼接进入 Transformer 块交互并输出残差图像。</li>
  <li><b>7 项跨平台与协议缺陷修复</b>：在不改动上游模型源码的前提下编写 60+ 模块化脚本，剥离原仓库 <code>accelerator="gpu"</code>/DDP 强耦合；修复去噪 <code>denoise_airnet.txt</code> 文件名缺失、<code>RainTrainL</code> 雨纹掩膜混入、<code>SOTS</code> 跨格式（JPG 雾图与 PNG 清晰图）配对及 Windows 进度文件原子替换锁冲突；动态实测确认现代 <code>scikit-image</code> / <code>torchvision</code> 与历史 <code>v0.19.3</code> / <code>v0.9.1</code> 在真实输出上的最大绝对差为 <b>0.0</b>，并开发支持任意图像边界安全暂停续跑的中文 GUI 控制台。</li>
</ul>

<h3>2.2 多源数据集像素哈希级防泄漏清洗</h3>
<ul>
  <li><b>跨训练/验证/测试集 GT 像素零交叉</b>：从去噪 <code>BSD400</code> 中检出并剔除 <b>75 张</b>与最终测试集或留出验证集清晰图（GT）像素完全相同的样本，从 <code>WED</code> 留出 16 张并排除 1 张同像素副本，冻结去噪训练 <code>5,052</code> 张；<code>CDD-11</code> 检出训练集内 4 组重复 GT 并整体锁定在训练侧（<code>1,123</code> 编号×11 类，留出 60 单例验证场景）；<code>LOLv1</code> 检出 3 组共 6 对同 GT 多曝光样本并整体移入验证集（<code>459</code> 训练 / <code>26</code> 验证 / <code>15</code> 测试）；<code>GoPro</code>（<code>2,103</code> 训练 / <code>1,111</code> 测试）按原始视频录制序列整体划分，彻底消除相邻视频帧泄漏。</li>
</ul>

<h2>三、四大核心实验定量结果与科学发现</h2>
<div class="callout">
  <b>口径严格区分</b>：<b>3.1 节</b>为官方发布预训练权重的全集复现评价；<b>3.2–3.4 节</b>均为本机无独显 CPU 上<b>从零随机初始化训练</b>（<code>128×128</code> 图块、<code>batch=1</code>、单随机种子 <code>seed=42</code>、固定取预定最终预算权重、整图中心裁至 16 倍数 <code>float32</code> 评价）的受控实验基线，不混同于多卡大 batch 充分收敛上限。
</div>

<h3>3.1 实验一：官方预训练模型三任务全集评价与公开指标对照（804 次）</h3>
<table>
  <thead>
    <tr>
      <th style="width:26%">任务与公开测试集</th>
      <th style="width:9%">样本数</th>
      <th style="width:20%">公开参考 PSNR / SSIM</th>
      <th style="width:22%">本机实测 PSNR / SSIM</th>
      <th style="width:12%">PSNR 差值</th>
      <th style="width:11%">SSIM 差值</th>
    </tr>
  </thead>
  <tbody>
    {''.join(pt_trs)}
  </tbody>
</table>
<p>
  <b>结果分析</b>：三种噪声强度去噪与 SOTS 户外去雾的 PSNR 复现偏差绝对值均 <code>≤ 0.016 dB</code>，证实模型加载、单次 <code>seed(0)</code> 连续噪声流及整图评价协议准确无误。<code>Rain100L</code> 实测 <code>37.4396 dB</code> 高于官方 README 表 <code>36.37 dB</code>（<code>+1.07 dB</code>），经核查上游官方仓库公开议题（Issue #35）中已有独立复现者测出 <code>~37.44 dB</code> 的一致结果；本报告严守科研诚信原样保留实测值，不做人为裁剪调参凑数。
</p>
<div class="fig-block">
  <img src="{fig_uri('01_预训练论文与实测对比.png')}" alt="预训练论文与实测对比" style="max-height:210px"/>
  <div class="cap">图 1：官方预训练模型公开参考值与本机 804 次实测指标对比</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('02_预训练去雨代表样例.png')}" alt="预训练去雨代表样例" style="max-height:185px"/>
  <div class="cap">图 2：官方预训练模型在 Rain100L 上的退化输入 / 模型复原 / 清晰目标三联示例</div>
</div>

<h3>3.2 实验二：三任务从零训练与 Prompt 注入层级受控消融（A/B/C 各 20,000 步，2,412 次评价）</h3>
<p>
  固定相同随机初始化（<code>seed=42</code>）、20,000 步数据采样序列与余弦退火学习率（纯训练计算各约 18–19 小时，100% 覆盖训练清单），通过 hook 将未启用层的生成提示张量置零（保留交互与降维结构，维持 <code>35.59M</code> 参数量一致），在相同 804 次测试集上对比 <b>A（深+中+浅全三层）</b>、<b>B（仅深层 <code>prompt3</code>，H/8）</b> 与 <b>C（仅浅层 <code>prompt1</code>，H/2）</b>：
</p>
<table>
  <thead>
    <tr>
      <th style="width:23%">评价组 (样本数)</th>
      <th style="width:16%">输入 PSNR / SSIM</th>
      <th style="width:19%">A 全部三层</th>
      <th style="width:18%">B 仅深层 (Δ vs A)</th>
      <th style="width:18%">C 仅浅层 (Δ vs A)</th>
      <th style="width:6%">最优</th>
    </tr>
  </thead>
  <tbody>
    {''.join(abc_trs)}
  </tbody>
</table>
<p>
  <b>核心消融发现</b>：<b>提示注入位置收益与退化模式的空间尺度特性显著耦合</b>（五组 PSNR 与 SSIM 排序完全一致）。① <b>去雾对浅层高分辨率提示高度敏感</b>：仅保留深层 B 组致 SOTS 去雾大跌 <b>-1.0068 dB</b>，仅保留浅层 C 组反而较全三层提升 <b>+0.2448 dB</b>，表明有限预算下接近输出端的浅层特征调控大气光色彩偏移与局部对比度更为直接；② <b>去雨与强噪声更依赖深层或多尺度协同</b>：形态学结构明显的去雨在仅深层 B 组最高（<code>+0.1442 dB</code>），而强高斯噪声（<code>σ=50</code>）破坏浅层纹理时，全三层协同 A 组最稳健（<code>26.1192 dB</code>）。
</p>
<div class="fig-block">
  <img src="{fig_uri('03_ABC提示层消融差值.png')}" alt="ABC提示层消融差值" style="max-height:215px"/>
  <div class="cap">图 3：A/B/C 三组提示注入位置消融在五个评价组上的相对 PSNR 差值</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('04_ABC去雾同图对比.png')}" alt="ABC去雾同图对比" style="max-height:205px"/>
  <div class="cap">图 4：SOTS 户外去雾困难样本上 A（全三层）/ B（仅深层）/ C（仅浅层）同图复原效果对比</div>
</div>

<h3>3.3 实验三：CDD-11 十一类单一与复合混合退化实验（37,059 步，2,200 次整图评价）</h3>
<p>
  在官方完整 CDD-11 数据集（<code>1,123</code> 清晰训练编号 × 11 类遍历 3 遍 = <code>37,059</code> 步）上从零训练原始三层提示模型，并在官方 <code>200</code> 个无重复清晰测试场景 × 11 类共 <code>2,200</code> 次整图上完成无先验盲复原评估：
</p>
<table>
  <thead>
    <tr>
      <th style="width:18%">退化类别</th>
      <th style="width:8%">样本</th>
      <th style="width:12%">输入 PSNR</th>
      <th style="width:13%">复原 PSNR</th>
      <th style="width:15%">ΔPSNR</th>
      <th style="width:11%">输入 SSIM</th>
      <th style="width:12%">复原 SSIM</th>
      <th style="width:11%">改善比例</th>
    </tr>
  </thead>
  <tbody>
    {''.join(cdd_trs)}
  </tbody>
</table>
<p>
  <b>混合退化规律总结</b>：单一模型在<b>全部 11/11 类上均实现平均 PSNR 与 SSIM 双项正向提升</b>（等权平均 PSNR <code>16.0019 → 22.2807 dB</code>，<code>+6.2788 dB</code>，总体单图改善率 <code>96.7%</code>）。随着退化重数由单因素增至三重叠加（“低光+雾+雪”最低，为 <code>19.8747 dB</code>），暗部信噪比损失、雾气散射与高频雪斑遮挡非线性耦合，复原上限呈阶梯式下降，印证多重耦合退化仍是开放场景统一复原的核心难点。
</p>
<div class="fig-block">
  <img src="{fig_uri('05_CDD十一类输入与复原.png')}" alt="CDD十一类输入与复原" style="max-height:220px"/>
  <div class="cap">图 5：CDD-11 十一类单一与复合退化的输入及模型复原 PSNR 对比</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('06_CDD低光加雾加雪对比.png')}" alt="CDD低光加雾加雪对比" style="max-height:190px"/>
  <div class="cap">图 6：最难三重复合退化（低光+雾+雪）中位提升样本对比（+5.428 dB）</div>
</div>

<h3>3.4 实验四：五任务扩展基线与 GoPro 去模糊失败诊断（30,000 步，1,930 次整图评价）</h3>
<p>
  纳入完整官方 GoPro 运动去模糊与 LOLv1 低光增强，采用均衡轮换从零训练原始三层提示模型 <code>30,000</code> 步（每任务 <code>6,000</code> 次更新），完成 7 个评价组共 <code>1,930</code> 次整图评价，并与三任务 A 组在共同 804 次测试样本上逐图对齐比较：
</p>
<table>
  <thead>
    <tr>
      <th style="width:21%">评价组</th>
      <th style="width:8%">样本</th>
      <th style="width:16%">输入 PSNR / SSIM</th>
      <th style="width:19%">五任务复原 PSNR / SSIM</th>
      <th style="width:13%">ΔPSNR</th>
      <th style="width:10%">单图改善率</th>
      <th style="width:13%">较三任务 A 差值</th>
    </tr>
  </thead>
  <tbody>
    {''.join(five_trs)}
  </tbody>
</table>
<ul>
  <li><b>GoPro 去模糊长尾退步序列诊断</b>：去噪、去雨、去雾与低光增强（<code>+12.6074 dB</code>）均获显著正增益；GoPro 虽整体均值微降 <code>-0.1221 dB</code>，但逐帧分析证实 <b>62.7%（697/1,111 帧）实际获得 PSNR 提升，全体样本 ΔPSNR 中位数为 +0.0162 dB</b>。均值负偏移高度集中于少数大尺度剧烈运动模糊序列（如序列 <code>GOPR0396_11_00</code> 连续 100 帧全降、序列均值 <code>-1.463 dB</code>、最差单帧 <code>-5.218 dB</code>）。核心原因指向：① <code>128×128</code> 裁剪图块相对 <code>1280×720</code> 整图视野过小，难以捕获长距离运动模糊核；② 单任务 <code>6,000</code> 步 <code>batch=1</code> 纯空域 L1 损失缺乏高频相位约束。</li>
  <li><b>多任务共同测试对比</b>：共同 804 次测试上五任务较三任务 A 组低 <code>0.56–1.10 dB</code>；因单任务更新预算（6,000 vs 6,667 步）及学习率轨迹同时变化，报告严谨将其列为待固定单任务预算进一步解耦验证的任务竞争线索。</li>
</ul>
<div class="fig-two">
  <div class="cell">
    <img src="{fig_uri('07_五任务输入与复原.png')}" alt="五任务输入与复原" style="max-height:195px"/>
    <div class="cap">图 7：五任务单一模型在 7 个评价组上的输入与复原 PSNR 对比</div>
  </div>
  <div class="cell">
    <img src="{fig_uri('08_五任务与三任务A共同对照.png')}" alt="五任务与三任务A共同对照" style="max-height:195px"/>
    <div class="cap">图 8：五任务模型与三任务 A 组在 804 次共同测试上的逐组对比</div>
  </div>
</div>
<div class="fig-block">
  <img src="{fig_uri('09_GoPro逐帧与序列诊断.png')}" alt="GoPro逐帧与序列诊断" style="max-height:220px"/>
  <div class="cap">图 9：GoPro 1,111 帧逐帧 PSNR 变化分布与 GOPR0396_11_00 序列退步诊断</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('10_训练损失与验证轨迹_损失.png')}" alt="训练损失轨迹" style="max-height:205px"/>
  <div class="cap">图 10：全部 5 组从零训练模型（累计 127,059 步）连续 100 步平均 L1 损失轨迹</div>
</div>
<div class="fig-block">
  <img src="{fig_uri('11_五任务去模糊最大退步对比.png')}" alt="五任务去模糊最大退步对比" style="max-height:175px"/>
  <div class="cap">图 11：五任务 GoPro 去模糊组内最大退步失败样例局部对比（样本 GOPR0396_11_00__000097，ΔPSNR -5.218 dB）</div>
</div>

<h2>四、实验局限性边界与下一阶段云端 GPU 推进计划</h2>
<h3>4.1 严谨方法学边界说明</h3>
<ul>
  <li><b>算力预算与收敛边界</b>：本机从零训练均为 CPU 上 <code>128×128</code> 图块、<code>batch=1</code>、单随机种子（<code>seed=42</code>）的有限预算基线，完成预定步数证明执行完整，不等于充分收敛，单种子差异亦不宣称统计显著性。</li>
  <li><b>消融与数据版本边界</b>：A/B/C 为提示生成输出置零消融（总参数量 35.59M 未减少）；正式汇报全部采用预定最终步数权重在整图 <code>float32</code> 输出上单次评价，绝不用测试集挑选最佳断点；去雾训练采用 <code>DA_dahazing</code> 6,000 对 ITS/OTS 混合包（含 3,000 OTS），<code>LOLv1</code> 采用经像素去重核验的固定公开镜像。</li>
</ul>

<h3>4.2 下一阶段推进计划（问题驱动、单变量控制）</h3>
<ul>
  <li><b>路线 1（五任务去模糊单变量受控改进，衔接指导手册可选优化项）</b>：先在已留出的 GoPro 独立验证序列上复查裁剪训练与整图推理的感受野差异（严禁根据测试序列删样本或调参）；保持任务划分与种子冻结，在云端 GPU 上开展单因素受控对照——优先测试<b>引入频域幅度/相位损失（<code>L1 + λ·L_FFT</code>）</b>或<b>增大训练图块（<code>128 → 192/256</code>）</b>对运动模糊高频恢复的提升。</li>
  <li><b>路线 2（迁移魔搭 / 实验室云端 GPU 充分收敛与补充消融）</b>：依托项目已解耦的 <code>IR_RESOURCE_ROOT</code> 接口无缝迁移至 Linux CUDA GPU，扩大 <code>batch_size</code> 与训练步数，在 3 个随机种子下检验提示位置结论稳健性，并补齐“0 提示纯主干”与“提示模板数量”消融。</li>
  <li><b>路线 3（AiOIR 前沿文献卡片体系化沉淀）</b>：结合实测发现的“提示尺度任务分化”与“三重耦合退化瓶颈”，系统整理 <code>Restormer → AirNet → PromptIR → 最新 MoE / 频域引导统一复原方法</code> 的结构化对比笔记，凝练开放真实世界复杂退化研究切入点。</li>
</ul>

</body>
</html>
"""


def render_pdf_via_edge(html_content: str, pdf_path: Path):
    edge_bin = find_edge_binary()
    if pdf_path.exists():
        pdf_path.unlink()
    with tempfile.TemporaryDirectory(prefix="ir_pdf_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        html_file = tmp_root / "report.html"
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
        if not pdf_path.is_file() or pdf_path.stat().st_size < 50_000:
            raise RuntimeError(
                f"Edge PDF 渲染失败 (exit={proc.returncode}): stdout={proc.stdout[-500:]} stderr={proc.stderr[-500:]}"
            )


def verify_markdown_links(md_path: Path) -> int:
    text = md_path.read_text(encoding="utf-8")
    pattern = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    for raw_target in pattern.findall(text):
        target = raw_target.strip().split()[0]
        if target.startswith(("http://", "https://", "mailto:", "#", "file://")):
            continue
        clean_rel = unquote(target.split("#")[0])
        if not clean_rel:
            continue
        resolved = (md_path.parent / clean_rel).resolve()
        assert resolved.exists(), f"{md_path.name} 存在无效相对路径链接: {raw_target} -> {resolved}"
        checked += 1
    return checked


def verify_pdf_output(pdf_path: Path) -> dict:
    assert pdf_path.is_file() and pdf_path.stat().st_size > 150_000
    raw = pdf_path.read_bytes()
    assert raw.startswith(b"%PDF-") and b"%%EOF" in raw[-2048:]
    pages = len(re.findall(rb"/Type\s*/Page\b", raw))
    assert 4 <= pages <= 14, f"PDF 页数异常: {pages}"
    return {
        "PDF路径": str(pdf_path.relative_to(ROOT)).replace("\\", "/"),
        "PDF字节": pdf_path.stat().st_size,
        "PDF页数": pages,
        "PDF_SHA256": sha256_file(pdf_path),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_records = prepare_figures()
    pretrain_rows, summary_rows = load_verified_metrics()
    html_content = build_print_html(pretrain_rows, summary_rows)
    pdf_path = OUT_DIR / "阶段工作总结报告.pdf"
    render_pdf_via_edge(html_content, pdf_path)

    pdf_info = verify_pdf_output(pdf_path)
    md_links_summary = verify_markdown_links(OUT_DIR / "阶段工作总结报告.md")
    md_links_readme = verify_markdown_links(ROOT / "README.md")
    md_links_start = verify_markdown_links(ROOT / "开始这里.md")

    qa = {
        "状态": "PASS",
        **pdf_info,
        "预训练评价核验条数": sum(int(r["样本数"]) for r in pretrain_rows),
        "自训练综合评价核验条数": sum(int(r["样本数"]) for r in summary_rows),
        "配图数量": len(fig_records),
        "阶段总结MD相对链接核验数": md_links_summary,
        "README相对链接核验数": md_links_readme,
        "开始这里相对链接核验数": md_links_start,
        "配图明细": fig_records,
    }
    (OUT_DIR / "交付自检记录.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in qa.items() if k != "配图明细"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
