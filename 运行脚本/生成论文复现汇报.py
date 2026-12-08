"""读取真实评价记录，生成中文汇报、校验索引及小型归档，不启动推理。"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from urllib.parse import quote
import zipfile

GROUPS = [
    ("去噪_σ15", 68, 33.98, 0.933),
    ("去噪_σ25", 68, 31.31, 0.888),
    ("去噪_σ50", 68, 28.06, 0.799),
    ("去雨_Rain100L", 100, 36.37, 0.972),
    ("去雾_SOTS户外", 500, 30.58, 0.974),
]
FULL_COUNT = 804
HERE = Path(__file__).resolve()
DLL_HANDLES = []
BT = chr(96)

def load_json(path, default=None):
    if not path.is_file():
        return {} if default is None else default
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def atomic_text(path, value, encoding="utf-8"):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding=encoding)
    os.replace(temporary, path)

def write_csv(path, rows, fields):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, output.getvalue(), "utf-8-sig")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None

def mean(rows, field):
    values = [number(row.get(field)) for row in rows]
    return statistics.fmean(values) if values and all(value is not None for value in values) else None

def fmt(value, digits=4):
    return "—" if value is None else f"{value:.{digits}f}"

def text_value(value):
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)

def markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", "<br>")
    return "\n".join([
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ])

def html_table(headers, rows):
    head = "<table><thead><tr>" + "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return head + "</tr></thead><tbody>" + body + "</tbody></table>"

def relative_url(path, root):
    return quote(path.relative_to(root).as_posix(), safe="/")

def bootstrap_dlls():
    library_bin = Path(sys.prefix) / "Library" / "bin"
    if os.name == "nt" and library_bin.is_dir():
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            DLL_HANDLES.append(os.add_dll_directory(str(library_bin)))

def plot_comparison(root):
    """标准Matplotlib科研图；在独立子进程中调用，失败则使用数值表。"""
    bootstrap_dlls()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(font_path)) if font_path.is_file() else FontProperties()
    data = load_json(root / "汇报生成数据.json")
    groups = data["分组"]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=160)
    for axis, metric in zip(axes, ("PSNR", "SSIM")):
        axis.plot(range(len(groups)), [row["论文" + metric] for row in groups], "o",
                  color="#334e7e", markersize=7, label="论文公开结果表")
        present = [(index, row["复原" + metric]) for index, row in enumerate(groups) if row["复原" + metric] is not None]
        if present:
            axis.plot([item[0] for item in present], [item[1] for item in present], "D",
                      color="#d86824", markersize=6, label="本机已完成样本均值")
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels([row["组别"].replace("_", "\n") + f"\n{row['已完成']}/{row['应完成']}" for row in groups],
                             fontproperties=font, fontsize=9)
        axis.set_ylabel("PSNR (dB)" if metric == "PSNR" else "SSIM")
        axis.set_title(metric + "：论文值与实测值", fontproperties=font, fontsize=12)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(prop=font, loc="best")
        axis.spines[["top", "right"]].set_visible(False)
    status = "804 次全集评价已完成；差异如实保留" if data["全集完成"] else "进度版：未完成全集，当前均值不能作为最终结果"
    fig.suptitle("PromptIR 论文指标复现 / " + status, fontproperties=font, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    temporary = root / "论文与实测对比.png.tmp"
    fig.savefig(temporary, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(temporary, root / "论文与实测对比.png")

def add_index(index, category, path, digest="", size="", note=""):
    index.append({"类别": category, "文件路径": str(path), "SHA256": digest, "字节数": size, "校验依据": note})

def main(root):
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"结果目录不存在：{root}")
    rows = read_csv(root / "逐图指标.csv")
    state = load_json(root / "实时状态.json")
    environment = load_json(root / "运行环境与协议.json")
    identity = load_json(root / "实验身份.json")
    verification = load_json(root / "完成核验.json")
    manifest = load_json(root / "冻结测试清单.json")
    recorded_paper = read_csv(root / "论文对照.csv")
    grouped, warnings, index = [], [], []
    if len(rows) != len({row.get("全局序号") for row in rows}):
        warnings.append("逐图CSV存在重复全局序号，不能确认完整性。")
    weight = identity.get("权重", {})
    if weight:
        add_index(index, "官方预训练权重", weight.get("路径", ""), weight.get("SHA256", ""),
                  weight.get("字节", ""), "评价前计算并冻结的实验身份SHA256；汇报不重复读取权重")
    for filename, digest in identity.get("源码SHA256", {}).items():
        path = root / "源码快照" / filename
        if not path.is_file() or sha256(path) != digest:
            warnings.append(f"冻结源码缺失或SHA不一致：{filename}")
    for name, target, paper_psnr, paper_ssim in GROUPS:
        selected = [row for row in rows if row.get("组别") == name]
        recorded = next((row for row in recorded_paper if row.get("组别") == name), {})
        grouped.append({
            "组别": name, "已完成": len(selected), "应完成": target,
            "输入PSNR": mean(selected, "输入PSNR"), "输入SSIM": mean(selected, "输入SSIM"),
            "复原PSNR": mean(selected, "复原PSNR"), "复原SSIM": mean(selected, "复原SSIM"),
            "论文PSNR": number(recorded.get("论文PSNR")) or paper_psnr,
            "论文SSIM": number(recorded.get("论文SSIM")) or paper_ssim,
        })
        if len(selected) != len({row.get("样本标识") for row in selected}):
            warnings.append(f"{name} 存在重复样本标识，不能确认完整性。")
        if selected and any(mean(selected, field) is None for field in ("输入PSNR", "输入SSIM", "复原PSNR", "复原SSIM")):
            warnings.append(f"{name} 存在缺失或非有限指标。")
    stored_png = stored_npy = stored_input = stored_gt = 0
    records = sorted((root / "逐图结果").glob("*/*/完成记录.json"))
    identity_sha = identity.get("实验身份SHA256")
    for record_path in records:
        record = load_json(record_path)
        if identity_sha and record.get("实验身份SHA256") != identity_sha:
            warnings.append(f"完成记录身份不一致：{record_path.relative_to(root)}")
        for relative_path, evidence in record.get("保存文件", {}).items():
            path = root / relative_path
            if isinstance(evidence, str):
                evidence = {"SHA256": evidence}
            add_index(index, "逐样本输出", path, evidence.get("SHA256", ""),
                      evidence.get("字节数", evidence.get("字节", "")), "评价器完成记录；本次未重读大型数组计算SHA")
            if not path.is_file():
                warnings.append(f"已记录输出文件缺失：{path}")
                continue
            expected_size = evidence.get("字节数", evidence.get("字节"))
            if expected_size is not None and path.stat().st_size != expected_size:
                warnings.append(f"输出文件字节数改变：{path}")
            stored_png += int(path.name == "模型复原.png")
            stored_npy += int(path.name == "复原_float32.npy")
            stored_input += int(path.name == "退化输入.png")
            stored_gt += int(path.name == "清晰目标.png")
        add_index(index, "逐样本完成记录", record_path, sha256(record_path), record_path.stat().st_size, "本次重算SHA256")
    for raw_path, evidence in manifest.get("原文件证据", {}).items():
        add_index(index, "测试源图像", raw_path, evidence.get("SHA256", ""),
                  evidence.get("字节数", evidence.get("字节", "")), "冻结测试清单中评价前计算的SHA256")
    if rows and len(records) != len(rows):
        warnings.append(f"逐图CSV有{len(rows)}条，完成记录有{len(records)}条，需检查是否正在写入或文件缺失。")
    from PIL import Image
    pictures = []
    for name, *_ in GROUPS:
        candidates = sorted((root / "汇报对比图" / name).glob("*.png"))
        if candidates:
            try:
                with Image.open(candidates[0]) as picture:
                    picture.verify()
                pictures.append((name, candidates[0]))
            except Exception as error:
                warnings.append(f"汇报示例图无法读取：{error}")
    completed_states = ("完整评价已完成", "已完成")
    status_completed = state.get("状态") in completed_states and verification.get("状态") in completed_states
    full = (status_completed and len(rows) == FULL_COUNT and
            all(row["已完成"] == row["应完成"] for row in grouped) and
            stored_png == stored_npy == stored_input == stored_gt == FULL_COUNT and not warnings)
    if not full:
        warnings.insert(0, "当前为进度版；即使冒烟测试标记已完成，也不代表804次全集评价完成。")
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    report_data = {"生成时间": generated, "全集完成": full, "评价次数": len(rows), "完整任务总数": FULL_COUNT,
                   "分组": grouped, "保存统计": {"复原PNG": stored_png, "float32数组": stored_npy,
                   "输入PNG": stored_input, "GTPNG": stored_gt, "完成记录": len(records)}, "警告": warnings}
    atomic_text(root / "汇报生成数据.json", json.dumps(report_data, ensure_ascii=False, indent=2))
    plot_available = False
    try:
        completed = subprocess.run([sys.executable, str(HERE), "--结果目录", str(root), "--仅绘图"],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        plot_available = completed.returncode == 0 and (root / "论文与实测对比.png").is_file()
        if not plot_available:
            atomic_text(root / "图表生成说明.txt", "标准Matplotlib图表未成功生成；请使用汇报中的数值表。\n" + completed.stdout + completed.stderr)
    except Exception as error:
        atomic_text(root / "图表生成说明.txt", f"标准Matplotlib图表不可用，数值表已保留：{error}\n")
    input_table = [[row["组别"], f"{row['已完成']}/{row['应完成']}", fmt(row["输入PSNR"]), fmt(row["复原PSNR"]),
                    fmt(row["输入SSIM"]), fmt(row["复原SSIM"])] for row in grouped]
    compare_table = []
    for row in grouped:
        complete = row["已完成"] == row["应完成"] and row["复原PSNR"] is not None and row["复原SSIM"] is not None
        compare_table.append([row["组别"], fmt(row["论文PSNR"], 2), fmt(row["复原PSNR"]),
            fmt(row["复原PSNR"] - row["论文PSNR"]) if complete else "待全集",
            fmt(row["论文SSIM"], 3), fmt(row["复原SSIM"]),
            fmt(row["复原SSIM"] - row["论文SSIM"]) if complete else "待全集"])
    environment_rows = [[key, text_value(value)] for key, value in environment.items() if key != "协议"]
    environment_rows += [["权重SHA256", weight.get("SHA256", "未记录")],
                         ["权重文件", weight.get("路径", "未记录")],
                         ["实验身份SHA256", identity_sha or "未记录"]]
    protocol = identity.get("协议", environment.get("协议", {}))
    protocol_rows = [[key, text_value(value)] for key, value in protocol.items()] if isinstance(protocol, dict) else [["评价协议", text_value(protocol)]]
    summary = (f"804次全集评价已完成，保存了{stored_png}张模型复原PNG和{stored_npy}份float32输出。" if full else
               f"评价尚未完成全集，目前落盘{len(rows)}/{FULL_COUNT}条指标、{stored_png}张复原PNG和{stored_npy}份float32输出；不得把当前分组均值用于宣称全集复现。")
    caveat = "本次复现发布权重及公开测试流程，并如实比较论文数值；不能称论文全部数字已严格复现。Rain100L约37.44 dB与论文36.37 dB的差异在官方仓库议题35中已有独立用户报告，作者尚无明确解释。本机结果高于论文也不能直接算复现成功。"
    paper_note = "对照列数值转录自作者官方仓库README的all-in-one公开结果表，并提供NeurIPS论文原文链接。原文表1的直接核对证据以“官方来源证据”目录为准；未完整获取或核对PDF时，不把README表格等同于已核验论文原文。"
    limitations = [
        "官方test.py使用os.listdir原始顺序；本机已冻结本机目录的原始顺序。论文作者机器当年的顺序未发布，因此不能保证去噪随机噪声与论文逐像素相同。",
        "噪声随机流按整个测试开始时seed=0一次，依次σ15、σ25、σ50连续消耗；不为匹配论文值重置每组随机流。",
        "RGB图像中心裁到16的倍数，float32数据范围[0,1]，PSNR/SSIM在未量化的模型clamp输出上计算；PNG仅供展示，重算应读取float32 NPY。",
        "旧版scikit-image的multichannel=True使用现代channel_axis=-1适配；旧版函数等价核对情况以运行环境与协议记录为准。",
        "历史GitHub发布资产没有digest；当前官方资产大小与本地一致，本地SHA已保存，不能仅凭大小宣称远端字节已完全核验。",
        "此处使用官方预训练模型，不代表A组本机两万步训练模型的评价，也不包含五任务、CDD-11或消融实验。",
    ]
    sources = [
        ("官方论文（NeurIPS 2023）", "https://proceedings.neurips.cc/paper_files/paper/2023/file/e187897ed7780a579a0d76fd4a35d107-Paper-Conference.pdf"),
        ("官方仓库与公开结果表", "https://github.com/va1shn9v/PromptIR"),
        ("官方预训练权重发布", "https://github.com/va1shn9v/PromptIR/releases/tag/v1.0"),
        ("Rain100L 37.44 dB公开讨论", "https://github.com/va1shn9v/PromptIR/issues/35"),
        ("作者确认SOTS outdoor", "https://github.com/va1shn9v/PromptIR/issues/4#issuecomment-1619449216"),
        ("作者确认彩色BSD68", "https://github.com/va1shn9v/PromptIR/issues/4#issuecomment-1621613235"),
    ]
    markdown = ["# PromptIR 论文 PSNR / SSIM 复现汇报", f"生成时间：{generated}\n\n{summary}\n\n{caveat}",
        "## 评价进度与输入、复原指标",
        markdown_table(["任务", "已完成/目标", "输入PSNR", "复原PSNR", "输入SSIM", "复原SSIM"], input_table),
        "## 论文与本机结果对照",
        "PSNR单位为dB；差值为本机减论文。未完成组显示当前均值，差值暂不作最终对比。\n\n" + paper_note,
        markdown_table(["任务", "论文PSNR", "实测PSNR", "PSNR差值", "论文SSIM", "实测SSIM", "SSIM差值"], compare_table)]
    if plot_available:
        markdown.append("![论文与实测对比](论文与实测对比.png)")
    markdown += ["## 官方协议与适配", markdown_table(["项目", "记录"], protocol_rows),
        "## 环境与运行信息", markdown_table(["项目", "记录"], environment_rows),
        "## 数据与输出保存",
        f"结果根目录：{BT}{root}{BT}\n\n逐图指标：{BT}逐图指标.csv{BT}；汇总：{BT}汇总指标.csv{BT}；冻结原文件证据：{BT}冻结测试清单.json{BT}；实验身份：{BT}实验身份.json{BT}；源码：{BT}源码快照/{BT}。\n\n"
        f"每样本目录：{BT}逐图结果/组别/样本目录/{BT}，保存退化输入、清晰目标、复原PNG、未量化float32 NPY及带SHA256的完成记录。已存在统计：输入PNG {stored_input}；GTPNG {stored_gt}；复原PNG {stored_png}；NPY {stored_npy}；完成记录 {len(records)}。\n\n"
        f"{BT}文件校验索引.csv{BT}收录源图像、源码、元数据与逐样本输出SHA；大数组SHA沿用评价器完成记录，生成汇报时不重复读取全部数组。\n\n"
        f"{BT}汇报材料.zip{BT}只打包小型记录、源码、官方来源证据和代表性对比图；完整804张PNG及NPY留存在原目录，未重复压缩。",
        "## 汇报用复原示例"]
    for name, picture in pictures:
        markdown.append(f"### {name}\n\n![{name}]({relative_url(picture, root)})")
    markdown += ["## 局限与待解释差异", "\n".join("- " + item for item in limitations),
        "## 核验提示", "\n".join("- " + item for item in warnings) if warnings else
        "804次全集计数、分组计数和输出文件存在性检查通过。文件SHA来源详见校验索引，未在本次汇报生成时重算全部大型NPY。",
        "## 官方来源", "\n".join(f"- [{label}]({url})" for label, url in sources),
        f"\n当前状态原文：{BT}{state.get('状态', '缺少实时状态')}{BT}；核验状态：{BT}{verification.get('状态', '缺少完成核验')}{BT}；实验身份SHA256：{BT}{identity_sha or '未记录'}{BT}。"]
    atomic_text(root / "汇报说明.md", "\n\n".join(markdown) + "\n")
    content = [f"<h1>PromptIR 论文 PSNR / SSIM 复现汇报</h1><p class='muted'>生成时间：{html.escape(generated)}</p>",
        f"<p class='status'>{html.escape(summary)}</p><p>{html.escape(caveat)}</p>",
        "<h2>评价进度与输入、复原指标</h2>",
        html_table(["任务", "已完成/目标", "输入PSNR", "复原PSNR", "输入SSIM", "复原SSIM"], input_table),
        "<h2>论文与实测对照</h2><p>" + html.escape(paper_note) + "</p>",
        html_table(["任务", "论文PSNR", "实测PSNR", "PSNR差值", "论文SSIM", "实测SSIM", "SSIM差值"], compare_table)]
    if plot_available:
        content.append('<img src="论文与实测对比.png" alt="论文与实测对比">')
    content += ["<h2>协议与环境</h2>", html_table(["协议", "记录"], protocol_rows),
        html_table(["运行信息", "记录"], environment_rows), "<h2>文件与数据留存</h2>",
        f"<p>完整结果目录：<code>{html.escape(str(root))}</code></p><p>已保存：复原 PNG {stored_png}，float32 NPY {stored_npy}，输入 PNG {stored_input}，GT PNG {stored_gt}。完整输出留在逐图结果目录；汇报ZIP只含小文件和示例图。</p>",
        '<p><a href="逐图指标.csv">逐图指标</a> · <a href="论文对照.csv">论文对照</a> · <a href="文件校验索引.csv">SHA256校验索引</a> · <a href="汇报材料.zip">汇报材料ZIP</a></p>']
    for name, picture in pictures:
        content.append(f'<h3>{html.escape(name)}</h3><img src="{relative_url(picture, root)}" alt="{html.escape(name)}复原示例">')
    content += ["<h2>局限与核验</h2><ul>" + "".join("<li>" + html.escape(item) + "</li>" for item in limitations + warnings) + "</ul>",
        "<h2>官方来源</h2><ul>" + "".join(f'<li><a href="{html.escape(url)}">{html.escape(label)}</a></li>' for label, url in sources) + "</ul>"]
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PromptIR 论文指标复现汇报</title><style>body{font-family:"Microsoft YaHei",sans-serif;max-width:1200px;margin:32px auto;padding:0 24px;color:#17253b;line-height:1.75}h1{font-size:28px}h2{margin-top:36px;border-bottom:1px solid #d9e0e8}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th,td{border:1px solid #d9e0e8;padding:10px;text-align:left;overflow-wrap:anywhere}th{background:#eef3fa}img{max-width:100%;height:auto;border:1px solid #d9e0e8}code{overflow-wrap:anywhere}.muted{color:#68788c}.status{background:#eaf1fb;padding:16px;border-left:4px solid #375d91}a{color:#225da0}@media print{body{max-width:none;margin:0}h2,table,img{break-inside:avoid}}</style><body>' + "\n".join(content) + "</body></html>"
    atomic_text(root / "汇报说明.html", document)
    # Tee可能在本生成器打印末行时仍向原日志追加；归档独立字节快照。
    live_log = root / "运行输出.log"
    if live_log.is_file():
        log_snapshot = root / "评价完成前运行输出快照.log"
        temporary_snapshot = log_snapshot.with_name(log_snapshot.name + ".tmp")
        temporary_snapshot.write_bytes(live_log.read_bytes())
        os.replace(temporary_snapshot, log_snapshot)
    small_files = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() in (".npy", ".zip", ".tmp"):
            continue
        relative = path.relative_to(root)
        if relative.parts[0] == "逐图结果" or path.name in ("文件校验索引.csv", "汇报包文件清单.csv", "运行输出.log", "运行锁.json"):
            continue
        if path.stat().st_size > 30 * 1024 * 1024:
            continue
        if len(relative.parts) == 1 or relative.parts[0] in ("源码快照", "官方来源证据", "汇报对比图", "协议核查"):
            small_files.append(path)
            add_index(index, "源码/小型结果/官方证据", path, sha256(path), path.stat().st_size, "本次重算SHA256")
    add_index(index, "汇报生成器源码", HERE, sha256(HERE), HERE.stat().st_size, "本次重算SHA256")
    write_csv(root / "文件校验索引.csv", index, ["类别", "文件路径", "SHA256", "字节数", "校验依据"])
    package = [(path, path.relative_to(root).as_posix()) for path in sorted(small_files)]
    package.extend([(root / "文件校验索引.csv", "文件校验索引.csv"), (HERE, "汇报工具/生成论文复现汇报.py")])
    package_rows = [{"包内路径": arcname, "原文件路径": str(path), "字节数": path.stat().st_size} for path, arcname in package]
    write_csv(root / "汇报包文件清单.csv", package_rows, ["包内路径", "原文件路径", "字节数"])
    package.append((root / "汇报包文件清单.csv", "汇报包文件清单.csv"))
    temporary_zip = root / "汇报材料.zip.tmp"
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, arcname in package:
            archive.write(path, arcname)
    os.replace(temporary_zip, root / "汇报材料.zip")
    print(json.dumps({"汇报目录": str(root), "全集完成": full, "已完成": len(rows), "复原PNG": stored_png,
        "float32数组": stored_npy, "图表已生成": plot_available, "汇报包文件数": len(package), "警告数": len(warnings)}, ensure_ascii=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--结果目录", type=Path, required=True)
    parser.add_argument("--仅绘图", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.仅绘图:
        plot_comparison(arguments.结果目录.resolve())
    else:
        main(arguments.结果目录)
