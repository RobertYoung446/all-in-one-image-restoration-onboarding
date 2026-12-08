"""只读取真实评价结果，生成本机 A 组 20000 步模型的中文测试汇报。

未完成 804 次时生成明确的阶段版；不会启动推理，也不会改写任何权重、
训练记录或官方预训练模型的结果。--自检只读取，不生成文件。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from urllib.parse import quote
import zipfile

from 文件共享读取 import read_bytes_shared, read_text_shared

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[1]
RESOURCE = Path("E:/图像复原实验资源")
DEFAULT_OUTPUT = RESOURCE / "本机两万步模型测试/2026年10月12日_A组20000步_完整评价"
DEFAULT_BASELINE = RESOURCE / "论文指标复现/2026年10月12日_官方协议完整评价"
TRAIN_RUN = PROJECT / "05_实验结果/记录/正式训练_A_全部提示"
TRAIN_AUDIT = PROJECT / "05_实验结果/记录/两万步完成核查"
TRAIN_CURVE = PROJECT / "05_实验结果/图片/两万步完成核查/训练与验证曲线.png"
GROUPS = [("去噪_σ15", 68), ("去噪_σ25", 68), ("去噪_σ50", 68),
          ("去雨_Rain100L", 100), ("去雾_SOTS户外", 500)]
EXPECTED_FINAL_SHA = "e43993a2b73e1f6d8192c70dc1e967ffb65e97154777dae3c93f208fef1f82b5"
ARTIFACTS = ("退化输入.png", "清晰目标.png", "模型复原.png", "复原_float32.npy")
DLL_HANDLES = []


def load_json(path, default=None):
    if not path.is_file():
        return {} if default is None else default
    return json.loads(read_text_shared(path, encoding="utf-8-sig"))


def read_csv(path):
    if not path.is_file():
        return []
    stream = io.StringIO(read_text_shared(path, encoding="utf-8-sig"), newline="")
    return list(csv.DictReader(stream))


def atomic_text(path, content, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".临时")
    # CSV 已含 CRLF；直接写字节，避免 Windows 再将 LF 转换为 CRLF。
    temporary.write_bytes(content.encode(encoding))
    os.replace(temporary, path)


def atomic_json(path, content):
    atomic_text(path, json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False))


def write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue(), "utf-8-sig")


def sha256(path):
    # 共享 DELETE，避免报告正在读取活跃 CSV/状态时阻止评价器原子替换。
    return hashlib.sha256(read_bytes_shared(path)).hexdigest()


def number(value):
    try:
        converted = float(value)
        return converted if math.isfinite(converted) else None
    except (TypeError, ValueError):
        return None


def mean(rows, name):
    values = [number(row.get(name)) for row in rows]
    return statistics.fmean(values) if values and all(value is not None for value in values) else None


def fmt(value, digits=4):
    return "待测" if value is None else f"{value:.{digits}f}"


def table(headers, rows, as_html=False):
    if as_html:
        head = "<table><thead><tr>" + "".join("<th>" + html.escape(str(x)) + "</th>" for x in headers) + "</tr></thead><tbody>"
        return head + "".join("<tr>" + "".join("<td>" + html.escape(str(x)) + "</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table>"
    cell = lambda value: str(value).replace("|", "\\|").replace("\n", "<br>")
    return "\n".join(["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(cell, row)) + " |" for row in rows)])


def relative_url(path, root):
    return quote(path.relative_to(root).as_posix(), safe="/")


def safe_relative(root, raw):
    path = (root / raw).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"记录中的输出路径超出结果目录：{raw}")
    return path


def record_outputs(record):
    return {Path(relative).name: (relative, info if isinstance(info, dict) else {"SHA256": info})
            for relative, info in record.get("保存文件", {}).items()}


def pair_key(row):
    return row.get("组别", ""), row.get("样本标识", "")


def analyse(root, baseline, rehash_all=False):
    """生成的数据全部来自完成记录；阶段对照只使用逐像素一致的同样本。"""
    root, baseline = root.resolve(), baseline.resolve()
    if root == baseline:
        raise ValueError("本机模型报告目录不能使用官方预训练结果目录")
    rows = read_csv(root / "逐图指标.csv")
    source = load_json(root / "模型来源.json")
    identity = load_json(root / "实验身份.json")
    state = load_json(root / "实时状态.json")
    verification = load_json(root / "完成核验.json")
    baseline_rows = read_csv(baseline / "逐图指标.csv")
    baseline_identity = load_json(baseline / "实验身份.json")
    baseline_verification = load_json(baseline / "完成核验.json")
    audit = load_json(TRAIN_AUDIT / "断点核查.json")
    analysis = load_json(TRAIN_AUDIT / "训练与验证分析.json")
    train_config = load_json(TRAIN_RUN / "实际配置.json")
    errors, notes, pairs, good_rows, file_index, alignment_rows = [], [], [], [], [], []
    identity_sha = identity.get("实验身份SHA256")
    model_weight = identity.get("权重", {})
    source_weight = source.get("权重", {})
    audited_weight = audit.get("断点", {}).get("最新断点.pth", {})
    model_verified = bool(identity and source and source.get("global_step") == 20000 and
        source_weight.get("SHA256") == model_weight.get("SHA256") == EXPECTED_FINAL_SHA and
        audited_weight.get("global_step") == 20000 and audited_weight.get("SHA256") == EXPECTED_FINAL_SHA and
        audited_weight.get("当前身份全部匹配") is True and audit.get("检查通过") is True and
        source.get("配置") == train_config and source.get("训练状态") == "预算训练结束" and
        identity.get("协议", {}).get("本机模型来源") == source)
    if not model_verified:
        (errors if identity or source or rows else notes).append(
            "尚未确认正式测试所用权重是已核查的 20000 步最终断点；目前只能生成待启动或核查版。")
    if model_verified:
        file_index.append({"类别": "20000步最终权重", "文件路径": model_weight.get("路径", ""),
                           "SHA256": EXPECTED_FINAL_SHA, "字节数": model_weight.get("字节", ""),
                           "核验方式": "训练断点核查与评价实验身份、模型来源三方一致；本报告不反序列化权重"})
    for label, experiment, directory in (("本机", identity, root), ("官方基线", baseline_identity, baseline)):
        if not experiment:
            continue
        identity_content = {key: value for key, value in experiment.items() if key != "实验身份SHA256"}
        identity_digest = hashlib.sha256(json.dumps(identity_content, ensure_ascii=False, sort_keys=True,
                                                    separators=(",", ":")).encode("utf-8")).hexdigest()
        if identity_digest != experiment.get("实验身份SHA256"):
            errors.append(f"{label}实验身份内容与身份SHA256不一致。")
        manifest_path = directory / "冻结测试清单.json"
        if not manifest_path.is_file() or sha256(manifest_path) != experiment.get("测试清单SHA256"):
            errors.append(f"{label}冻结测试清单缺失或SHA256改变。")
        if label == "本机":
            for filename, digest in experiment.get("源码SHA256", {}).items():
                snapshot = directory / "源码快照" / filename
                if not snapshot.is_file() or sha256(snapshot) != digest:
                    errors.append(f"冻结源码缺失或SHA256改变：{filename}")
    baseline_counts = {name: sum(row.get("组别") == name for row in baseline_rows) for name, _ in GROUPS}
    baseline_ready = (len(baseline_rows) == 804 and len({pair_key(r) for r in baseline_rows}) == 804 and
                      all(baseline_counts[name] == target for name, target in GROUPS) and
                      baseline_verification.get("状态") in ("完整评价已完成", "已完成") and
                      baseline_verification.get("样本数") == 804 and
                      baseline_verification.get("实验身份SHA256") == baseline_identity.get("实验身份SHA256"))
    if not baseline_ready:
        errors.append("官方预训练基线未通过 804 条全集完成核验，暂不形成正式模型对照。")
    if identity and identity.get("测试清单SHA256") != baseline_identity.get("测试清单SHA256"):
        errors.append("本机模型与官方基线的冻结测试清单 SHA256 不一致。")
    essential_protocol = ("批量", "顺序", "随机数", "裁剪", "噪声", "张量", "指标", "输出")
    if identity:
        for field in essential_protocol:
            if identity.get("协议", {}).get(field) != baseline_identity.get("协议", {}).get(field):
                errors.append(f"评价协议与官方基线不同：{field}")
    baseline_map = {pair_key(row): row for row in baseline_rows}
    cache = {}

    def verified_digest(path, info):
        expected = info.get("SHA256")
        if not expected or not path.is_file():
            return None
        size = info.get("字节", info.get("字节数"))
        if size is not None and path.stat().st_size != size:
            return None
        if path not in cache:
            cache[path] = sha256(path)
        return cache[path] if cache[path] == expected else None

    artifact_counts = {name: 0 for name in ARTIFACTS}
    seen_pairs, seen_sequence = set(), set()
    for row in rows:
        key = pair_key(row)
        if key in seen_pairs or row.get("全局序号") in seen_sequence:
            errors.append(f"逐图 CSV 样本标识或全局序号重复：{key}")
            continue
        seen_pairs.add(key)
        seen_sequence.add(row.get("全局序号"))
        if key[0] not in dict(GROUPS):
            errors.append(f"未知测试组：{key[0]}")
            continue
        sample_dir = root / "逐图结果" / key[0] / key[1]
        record_path = sample_dir / "完成记录.json"
        if not record_path.is_file():
            errors.append(f"CSV 对应的完成记录缺失：{key}")
            continue
        record = load_json(record_path)
        if not identity_sha or record.get("实验身份SHA256") != identity_sha:
            errors.append(f"样本实验身份不一致：{key}")
            continue
        metric = record.get("指标", {})
        if pair_key(metric) != key or str(metric.get("全局序号")) != row.get("全局序号"):
            errors.append(f"完成记录样本键与 CSV 不一致：{key}")
            continue
        if any(number(row.get(field)) is None or number(row.get(field)) != number(metric.get(field))
               for field in ("输入PSNR", "输入SSIM", "复原PSNR", "复原SSIM")):
            errors.append(f"指标非有限或 CSV 与完成记录不一致：{key}")
            continue
        outputs = record_outputs(record)
        artifacts_ok = True
        for name in ARTIFACTS:
            if name not in outputs:
                errors.append(f"样本缺少已记录产物：{key} / {name}")
                artifacts_ok = False
                continue
            relative, info = outputs[name]
            path = safe_relative(root, relative)
            expected_size = info.get("字节", info.get("字节数"))
            exists = path.is_file() and expected_size is not None and path.stat().st_size == expected_size and bool(info.get("SHA256"))
            if not exists or (rehash_all and not verified_digest(path, info)):
                errors.append(f"产物不存在、大小改变或 SHA 核验失败：{key} / {name}")
                artifacts_ok = False
                continue
            artifact_counts[name] += 1
            file_index.append({"类别": "逐样本产物", "文件路径": str(path), "SHA256": info.get("SHA256"),
                               "字节数": expected_size, "核验方式": "本次重算 SHA256" if rehash_all else "存在与字节数核验；SHA256来自评价器原子完成记录"})
        if not artifacts_ok:
            continue
        good_rows.append(row)
        file_index.append({"类别": "完成记录", "文件路径": str(record_path), "SHA256": sha256(record_path),
                           "字节数": record_path.stat().st_size, "核验方式": "本次重算SHA256"})
        baseline_row = baseline_map.get(key)
        baseline_record_path = baseline / "逐图结果" / key[0] / key[1] / "完成记录.json"
        alignment = {"组别": key[0], "样本标识": key[1], "结果": "不通过", "说明": "官方同样本不存在"}
        if baseline_row and baseline_record_path.is_file() and baseline_ready:
            official_record = load_json(baseline_record_path)
            official_outputs = record_outputs(official_record)
            aligned = official_record.get("实验身份SHA256") == baseline_identity.get("实验身份SHA256")
            for name in ("退化输入.png", "清晰目标.png"):
                own = outputs.get(name)
                other = official_outputs.get(name)
                if not own or not other:
                    aligned = False
                    continue
                own_digest = verified_digest(safe_relative(root, own[0]), own[1])
                other_digest = verified_digest(safe_relative(baseline, other[0]), other[1])
                alignment[name + "SHA256"] = own_digest or "核验失败"
                alignment["官方" + name + "SHA256"] = other_digest or "核验失败"
                aligned = aligned and bool(own_digest) and own_digest == other_digest
            for field in ("全局序号", "组内序号", "评价宽", "评价高"):
                aligned = aligned and row.get(field) == baseline_row.get(field)
            for field in ("输入PSNR", "输入SSIM", "复原PSNR", "复原SSIM"):
                aligned = aligned and number(baseline_row.get(field)) == number(official_record.get("指标", {}).get(field))
            for field in ("输入PSNR", "输入SSIM"):
                own, other = number(row.get(field)), number(baseline_row.get(field))
                aligned = aligned and own is not None and other is not None and abs(own - other) < 1e-10
            if aligned:
                pairs.append((row, baseline_row))
                alignment.update({"结果": "通过", "说明": "输入与GT实际文件SHA均匹配完成记录，且与官方同样本逐像素一致"})
            else:
                alignment["说明"] = "输入、GT、尺寸或输入指标与官方同样本不一致；未纳入公平对照"
        if alignment["结果"] != "通过":
            errors.append(f"同样本对齐未通过：{key}，{alignment['说明']}")
        alignment_rows.append(alignment)
    existing_records = len(list((root / "逐图结果").glob("*/*/完成记录.json")))
    if existing_records != len(rows):
        notes.append(f"完成记录 {existing_records} 份，CSV {len(rows)} 行；测试运行中可能刚提交新记录，下一次汇报将更新。")
    group_data = []
    for name, target in GROUPS:
        local = [row for row in good_rows if row.get("组别") == name]
        aligned_local = [left for left, right in pairs if left["组别"] == name]
        aligned_official = [right for left, right in pairs if left["组别"] == name]
        official_all = [row for row in baseline_rows if row.get("组别") == name]
        item = {"组别": name, "已完成": len(local), "目标": target, "同样本对齐数": len(aligned_local),
                "输入PSNR": mean(local, "输入PSNR"), "输入SSIM": mean(local, "输入SSIM"),
                "两万步PSNR": mean(local, "复原PSNR"), "两万步SSIM": mean(local, "复原SSIM"),
                "同样本两万步PSNR": mean(aligned_local, "复原PSNR"), "同样本两万步SSIM": mean(aligned_local, "复原SSIM"),
                "同样本官方PSNR": mean(aligned_official, "复原PSNR"), "同样本官方SSIM": mean(aligned_official, "复原SSIM"),
                "官方全集PSNR": mean(official_all, "复原PSNR") if baseline_ready else None,
                "官方全集SSIM": mean(official_all, "复原SSIM") if baseline_ready else None}
        for metric in ("PSNR", "SSIM"):
            a, b, c = item["同样本两万步" + metric], item["同样本官方" + metric], item["输入" + metric]
            item[metric + "差值_两万步减官方同样本"] = a - b if a is not None and b is not None else None
            a = item["两万步" + metric]
            item[metric + "提升_两万步减输入"] = a - c if a is not None and c is not None else None
        group_data.append(item)
    full = bool(model_verified and not errors and len(good_rows) == len(rows) == existing_records == len(pairs) == 804 and
                all(g["已完成"] == g["同样本对齐数"] == g["目标"] for g in group_data) and
                all(n == 804 for n in artifact_counts.values()) and
                state.get("状态") in ("完整评价已完成", "已完成") and
                verification.get("状态") in ("完整评价已完成", "已完成") and
                verification.get("样本数") == 804 and verification.get("目标") == 804 and
                verification.get("实验身份SHA256") == identity_sha)
    return {"生成时间北京时间": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            "结果目录": str(root), "官方基线目录": str(baseline), "正式全集完成": full,
            "模型20000步身份核验通过": model_verified, "已完成": len(good_rows), "目标": 804,
            "同样本公平对照数": len(pairs), "CSV行数": len(rows), "完成记录数": existing_records,
            "分组": group_data, "产物统计": artifact_counts, "核验问题": errors, "进度说明": notes,
            "状态": state, "模型来源": source, "实验身份": identity, "官方基线身份": baseline_identity,
            "训练分析": analysis, "训练实际配置": train_config, "文件校验索引": file_index,
            "逐图同样本对齐核验": alignment_rows, "重算所有产物SHA": rehash_all}


def bootstrap_dlls():
    library_bin = Path(sys.prefix) / "Library/bin"
    if os.name == "nt" and library_bin.is_dir():
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            DLL_HANDLES.append(os.add_dll_directory(str(library_bin)))


def plot_comparison(root):
    bootstrap_dlls()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(font_path)) if font_path.is_file() else FontProperties()
    data = load_json(root / "汇报生成数据.json")
    groups = data["分组"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=160)
    for axis, metric in zip(axes, ("PSNR", "SSIM")):
        shown = False
        for prefix, marker, color, label in (("同样本官方", "o", "#365c89", "官方预训练：相同样本"),
                                            ("同样本两万步", "D", "#dc7830", "本机20000步：相同样本")):
            present = [(index, row[prefix + metric]) for index, row in enumerate(groups) if row[prefix + metric] is not None]
            if present:
                shown = True
                axis.plot([p[0] for p in present], [p[1] for p in present], marker,
                          color=color, markersize=7, label=label)
        if shown:
            axis.legend(prop=font, fontsize=9, loc="best")
        else:
            axis.text(.5, .5, "正式测试待启动，无测试指标", transform=axis.transAxes,
                      fontproperties=font, fontsize=13, ha="center", color="#6b7482")
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels([g["组别"].replace("_", "\n") + f"\n对齐 {g['同样本对齐数']}/{g['目标']}" for g in groups],
                             fontproperties=font, fontsize=9)
        axis.set_ylabel("PSNR (dB)" if metric == "PSNR" else "SSIM")
        axis.set_title(metric + "：相同输入、相同GT、相同协议", fontproperties=font, fontsize=12)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.25)
    progress = "804 次正式全集评价" if data["正式全集完成"] else f"阶段版 {data['已完成']}/804；不能当作全集结果"
    fig.suptitle("本机 A 组 20000 步 / " + progress, fontproperties=font, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93))
    temporary = root / "官方预训练与两万步模型对比.png.临时"
    fig.savefig(temporary, format="png", bbox_inches="tight")
    plt.close(fig)
    os.replace(temporary, root / "官方预训练与两万步模型对比.png")


def copy_training_evidence(root):
    copied = []
    selections = [(TRAIN_CURVE, "训练与验证曲线.png"),
                  (TRAIN_AUDIT / "断点核查.json", "断点核查.json"),
                  (TRAIN_AUDIT / "训练与验证分析.json", "训练与验证分析.json"),
                  (TRAIN_AUDIT / "全部验证曲线.csv", "全部验证曲线.csv"),
                  (TRAIN_RUN / "实际配置.json", "训练实际配置.json"),
                  (TRAIN_RUN / "运行状态.json", "训练完成状态.json"),
                  (TRAIN_RUN / "身份校验.json", "训练身份校验.json"),
                  (TRAIN_RUN / "训练日志.csv", "训练日志_20000步.csv")]
    destination = root / "训练过程证据"
    destination.mkdir(parents=True, exist_ok=True)
    for source, name in selections:
        if source.is_file():
            target = destination / name
            shutil.copy2(source, target)
            copied.append({"类别": "训练过程证据", "文件路径": str(target), "SHA256": sha256(target),
                           "字节数": target.stat().st_size, "核验方式": "只读复制现有证据，本次重算SHA256；不改原件"})
    return copied


def report(root, baseline, rehash_all=False):
    root, baseline = root.resolve(), baseline.resolve()
    if root == baseline:
        raise ValueError("禁止覆盖官方预训练结果目录")
    root.mkdir(parents=True, exist_ok=True)
    data = analyse(root, baseline, rehash_all)
    copied = copy_training_evidence(root)
    data["文件校验索引"].extend(copied)
    atomic_json(root / "汇报生成数据.json", {k: v for k, v in data.items() if k not in ("文件校验索引", "逐图同样本对齐核验")})
    compare_fields = ["组别", "已完成", "目标", "同样本对齐数", "输入PSNR", "两万步PSNR", "输入SSIM", "两万步SSIM",
                      "同样本官方PSNR", "同样本两万步PSNR", "PSNR差值_两万步减官方同样本",
                      "同样本官方SSIM", "同样本两万步SSIM", "SSIM差值_两万步减官方同样本",
                      "官方全集PSNR", "官方全集SSIM", "PSNR提升_两万步减输入", "SSIM提升_两万步减输入"]
    write_csv(root / "官方预训练与自训练对照.csv", data["分组"], compare_fields)
    alignment_fields = ["组别", "样本标识", "结果", "说明", "退化输入.pngSHA256", "官方退化输入.pngSHA256",
                        "清晰目标.pngSHA256", "官方清晰目标.pngSHA256"]
    write_csv(root / "逐图同样本对齐核验.csv", data["逐图同样本对齐核验"], alignment_fields)
    atomic_json(root / "汇报完整性核验.json", {k: data[k] for k in ("生成时间北京时间", "正式全集完成", "模型20000步身份核验通过",
                "已完成", "目标", "同样本公平对照数", "CSV行数", "完成记录数", "产物统计", "核验问题", "进度说明", "重算所有产物SHA")})
    plotted = False
    try:
        child = subprocess.run([sys.executable, str(HERE), "--结果目录", str(root), "--仅绘图"],
                               capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        plotted = child.returncode == 0 and (root / "官方预训练与两万步模型对比.png").is_file()
        if not plotted:
            atomic_text(root / "图表生成说明.txt", "图表暂不可用，请使用数值表。\n" + child.stdout + child.stderr)
    except Exception as error:
        atomic_text(root / "图表生成说明.txt", f"图表暂不可用，请使用数值表。\n{error}\n")
    full, count = data["正式全集完成"], data["已完成"]
    completion_failed = data["状态"].get("状态") in ("完整评价已完成", "已完成") and not full
    version = "正式完整测试版" if full else "核验未通过版" if completion_failed else "待启动版" if count == 0 and not data["实验身份"] else "阶段测试版"
    summary = ("20000 步最终模型已完成 804/804 次正式测试，同样本输入与GT对齐及产物完整性检查通过。" if full else
               f"正式测试已完成 {count}/804 次；本材料为{version}，尚不能给出全集测试结论。")
    if completion_failed:
        summary = f"运行状态记录为已完成，但报告完整性核验未通过；可确认 {count}/804 次产物，不能交付为最终测试结果。请检查“核验信息”。"
    scope = "本实验评价随机初始化训练得到的 A 组最终 20000 步权重，三个提示层均启用。它属于本机 CPU 有限预算实验，不是论文原训练预算的完整复现。官方预训练模型用作相同协议下的性能基线。"
    fairness = "表中的官方同样本值只对当前已测且输入、GT实际文件SHA256与官方记录一致的样本重新求均值；阶段值不会与官方全集均值混作公平差异。差值为本机20000步减官方同样本，PSNR单位dB。804次全完成后，同样本即正式全集。"
    training = data["训练分析"]
    config = data["训练实际配置"]
    weight = data["实验身份"].get("权重", {})
    train_rows = [["实验/初始化", config.get("实验编号", "待核验") + " / " + config.get("初始化", "待核验")],
                  ["优化步数/批量/训练图块", f"{training.get('实际训练步数', '待核验')} / {config.get('批大小', '待核验')} / {config.get('图块', '待核验')}×{config.get('图块', '待核验')}"],
                  ["优化器/设备/线程", f"AdamW（冻结训练脚本与断点核查） / CPU FP32 / {config.get('线程', '待核验')}"],
                  ["学习率/预热", f"{config.get('学习率', '待核验')} → {config.get('最低学习率', '待核验')} / {config.get('预热步数', '待核验')} 步"],
                  ["提示层/随机种子", f"{config.get('启用提示层', '待核验')} / {config.get('随机种子', '待核验')}"],
                  ["验证频率/轮数", f"每 {config.get('验证间隔', '待核验')} 步 / {training.get('验证轮数', '待核验')} 轮"],
                  ["累计训练计算时间", f"{fmt(number(training.get('训练步耗时合计小时')), 2)} 小时（只含训练步，不等于总墙钟时间）"],
                  ["最终模型步数", str(data["模型来源"].get("global_step", "待启动核验"))],
                  ["最终权重", weight.get("路径", "尚未生成评价身份")],
                  ["最终权重SHA256", weight.get("SHA256", "尚未生成评价身份")],
                  ["20000步身份核验", "通过" if data["模型20000步身份核验通过"] else "待核验"]]
    tasks = training.get("任务训练与成果", [])
    task_rows = [[t.get("任务"), t.get("训练清单样本数"), t.get("实际优化步数"), t.get("覆盖原始样本数")] for t in tasks]
    test_headers = ["测试组", "已完成/目标", "输入PSNR", "两万步PSNR", "相对输入提升", "输入SSIM", "两万步SSIM"]
    test_rows = [[g["组别"], f"{g['已完成']}/{g['目标']}", fmt(g["输入PSNR"]), fmt(g["两万步PSNR"]),
                  fmt(g["PSNR提升_两万步减输入"]), fmt(g["输入SSIM"]), fmt(g["两万步SSIM"])] for g in data["分组"]]
    comparison_headers = ["测试组", "同样本数", "官方PSNR", "两万步PSNR", "PSNR差值", "官方SSIM", "两万步SSIM", "SSIM差值"]
    comparison_rows = [[g["组别"], g["同样本对齐数"], fmt(g["同样本官方PSNR"]), fmt(g["同样本两万步PSNR"]),
                        fmt(g["PSNR差值_两万步减官方同样本"]), fmt(g["同样本官方SSIM"]), fmt(g["同样本两万步SSIM"]),
                        fmt(g["SSIM差值_两万步减官方同样本"])] for g in data["分组"]]
    validation_note = ("训练期间每个任务只有4个独立清晰场景，采用128中心裁剪；去噪3种强度共12次、去雨4次、去雾4次，共20次评价/轮。"
                       "这些是训练过程的独立小验证集，用于观察和选择模型，不能填入CBSD68、Rain100L或SOTS全集测试表。"
                       "综合小验证最优保存于16500步；本次测试明确使用20000步最终断点，不混用两个模型。"
                       "曲线是训练结束时保存的历史证据，图中的‘正式测试全集尚未评价’只代表当时；当前正式测试进度及完成状态以本报告为准。")
    verification_rows = [["指标来源", "clamp后的未量化float32；PNG仅展示，重算读取复原_float32.npy"],
                         ["测试输入", "官方已完成评价的冻结顺序；全局seed=0一次；σ15→σ25→σ50→Rain100L→SOTS户外"],
                         ["图像协议", "官方中心裁为16倍数，不缩放、不分块；RGB [0,1]；同一PSNR/SSIM实现"],
                         ["公平对照", f"{data['同样本公平对照数']}个样本的输入PNG及GT PNG实际SHA256与官方基线一致"],
                         ["完整输出", "输入PNG、GT PNG、复原PNG、float32 NPY、逐图完成记录与SHA256"],
                         ["最终状态", data["状态"].get("状态", "测试待启动")],
                         ["实验身份SHA256", data["实验身份"].get("实验身份SHA256", "待启动生成")]]
    limitations = ["20000指优化步数；batch=1，每步使用一个128图块，不是20000轮完整数据遍历。",
                   "有限预算、单随机种子、CPU训练；不能仅因达到20000步宣称充分收敛或复现论文训练结果。",
                   "去噪、去雨、去雾训练实际更新次数为6667、6667、6666，训练数据量与论文预算不同。",
                   "同一输入与评价协议可比较模型质量；性能差距不能只归因于Prompt Block，因为没有配套等预算消融组。",
                   "本次不包含五任务、CDD-11完整训练与测试，也不把此前短程验证当作完整实验。",
                   "阶段报告中的已测样本均值不代表全集；待804次完成和完整性核验通过后更新结论。"]
    if full:
        conclusions = []
        for g in data["分组"]:
            conclusions.append(f"{g['组别']}：{fmt(g['两万步PSNR'])} dB / SSIM {fmt(g['两万步SSIM'])}；"
                               f"相对输入PSNR {g['PSNR提升_两万步减输入']:+.4f} dB；相对官方预训练 {g['PSNR差值_两万步减官方同样本']:+.4f} dB。")
        conclusion = "\n".join(conclusions) + "\n\n这些结果量化了当前训练预算下模型的实际能力；不根据测试集结果选择或回改本次权重。"
    else:
        conclusion = f"目前只能汇报训练预算已完成、正式测试进度 {count}/804 和已测同样本结果。完整测试结束后再讨论各任务整体质量与官方预训练差距。"
    figures = []
    from PIL import Image
    for name, _ in GROUPS:
        candidates = sorted((root / "汇报对比图" / name).glob("*.png"))
        if candidates:
            with Image.open(candidates[0]) as picture:
                picture.verify()
            figures.append((name, candidates[0]))
    md = ["# 本机 A 组 20000 步模型测试汇报", f"版本：{version}；北京时间：{data['生成时间北京时间']}\n\n{summary}\n\n{scope}",
          "## 训练完成了什么", table(["项目", "实际记录"], train_rows),
          table(["任务", "训练清单图像数", "实际优化步数", "覆盖原始图像数"], task_rows),
          "## 正式测试结果", "CBSD68 68×3、Rain100L 100、SOTS户外500，共804次。尚未测出的指标显示“待测”。",
          table(test_headers, test_rows), "## 与官方预训练的同样本比较", fairness,
          table(comparison_headers, comparison_rows)]
    if plotted:
        md.append("![官方预训练与两万步同样本比较](官方预训练与两万步模型对比.png)")
    md += ["## 训练曲线与验证集的作用", validation_note]
    if (root / "训练过程证据/训练与验证曲线.png").is_file():
        md.append("![训练与小验证曲线，非正式全集测试结果](训练过程证据/训练与验证曲线.png)")
    md += ["## 评价协议与可追溯性", table(["项目", "证据"], verification_rows),
           "## 复原图像示例", "各组按冻结测试顺序选择首张，避免按效果挑图；三列为退化输入、本机20000步复原、清晰GT。"]
    for name, picture in figures:
        md.append(f"### {name}\n\n![{name}]({relative_url(picture, root)})")
    md += ["## 可以汇报的结论", conclusion, "## 范围与限制", "\n".join("- " + s for s in limitations),
           "## 文件保存与核验", f"完整结果目录：`{root}`。\n\n`逐图指标.csv`是正式测试指标；`官方预训练与自训练对照.csv`同时列出同样本对照与单独标注的官方全集基线；`逐图同样本对齐核验.csv`保存配对证据。\n\n"
           "`逐图结果`保存全部PNG和float32 NPY；`汇报材料.zip`只含报告、代表图、训练证据、源码和元数据，不包含全部逐图大文件或模型权重。完整产物保留在原目录，压缩包不能代替原始数据备份。\n\n"
           "`文件校验索引.csv`记录SHA来源；输入/GT实际SHA在本次生成报告时重算，默认大型模型输出沿用完成记录SHA并检查大小。加`--重算全部SHA`可读取全部输出进行重算。",
           "## 核验信息", "\n".join("- " + s for s in data["核验问题"] + data["进度说明"]) or "804次计数、分组、权重20000步身份、产物和同样本对齐检查通过。"]
    atomic_text(root / "汇报说明.md", "\n\n".join(md) + "\n")
    content = [f"<h1>本机 A 组 20000 步模型测试汇报</h1><p class='muted'>{html.escape(version)} · 北京时间 {html.escape(data['生成时间北京时间'])}</p>",
               f"<p class='status'>{html.escape(summary)}</p><p>{html.escape(scope)}</p>",
               "<h2>训练完成了什么</h2>", table(["项目", "实际记录"], train_rows, True),
               table(["任务", "训练清单图像数", "实际优化步数", "覆盖原始图像数"], task_rows, True),
               "<h2>正式测试结果</h2><p>共804次；待测指标为空缺，不填入小验证数字。</p>", table(test_headers, test_rows, True),
               "<h2>与官方预训练的同样本比较</h2><p>" + html.escape(fairness) + "</p>", table(comparison_headers, comparison_rows, True)]
    if plotted:
        content.append('<img src="官方预训练与两万步模型对比.png" alt="官方预训练与两万步同样本指标比较">')
    content += ["<h2>训练曲线与验证集的作用</h2><p>" + html.escape(validation_note) + "</p>"]
    if (root / "训练过程证据/训练与验证曲线.png").is_file():
        content.append('<img src="训练过程证据/训练与验证曲线.png" alt="训练与小验证曲线，不是正式测试数字">')
    content += ["<h2>评价协议与可追溯性</h2>", table(["项目", "证据"], verification_rows, True),
                "<h2>复原图像</h2><p>各组按冻结顺序选择首张，三列为退化输入、本机复原、清晰GT。</p>"]
    for name, picture in figures:
        content.append(f'<h3>{html.escape(name)}</h3><img src="{relative_url(picture, root)}" alt="{html.escape(name)}">')
    content += ["<h2>可以汇报的结论</h2><p>" + html.escape(conclusion).replace("\n", "<br>") + "</p>",
                "<h2>范围与限制</h2><ul>" + "".join("<li>" + html.escape(s) + "</li>" for s in limitations) + "</ul>",
                "<h2>文件与数据留存</h2><p>完整结果目录：<code>" + html.escape(str(root)) + "</code></p>",
                '<p><a href="官方预训练与自训练对照.csv">同样本指标对照</a> · <a href="逐图同样本对齐核验.csv">逐图输入/GT核验</a> · <a href="汇报提纲与讲稿.md">汇报讲稿</a> · <a href="汇报材料.zip">汇报压缩包</a></p>',
                "<p>完整PNG和NPY保留在逐图结果目录。ZIP只含小型证据与代表图，不包含全量产物及模型权重。</p>",
                "<h2>核验信息</h2><ul>" + "".join("<li>" + html.escape(s) + "</li>" for s in data["核验问题"] + data["进度说明"]) + "</ul>"]
    style = 'body{font-family:"Microsoft YaHei",sans-serif;max-width:1200px;margin:32px auto;padding:0 24px;color:#17253b;line-height:1.75}h1{font-size:28px}h2{margin-top:36px;border-bottom:1px solid #dae1eb}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th,td{border:1px solid #dae1eb;padding:9px;text-align:left;overflow-wrap:anywhere}th{background:#eef3fa}img{max-width:100%;height:auto;border:1px solid #dae1eb}code{overflow-wrap:anywhere}.muted{color:#68788c}.status{background:#eaf1fb;padding:16px;border-left:4px solid #375d91}a{color:#225da0}@media print{body{max-width:none;margin:0}h2,table,img{break-inside:avoid}}'
    atomic_text(root / "汇报说明.html", '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>本机20000步模型测试汇报</title><style>' + style + '</style><body>' + "\n".join(content) + '</body></html>')
    talk = ["# 本机两万步模型：5页汇报提纲与讲稿", f"{version}，实际正式测试进度 {count}/804。", 
            "## 第1页：目标和模型身份（约40秒）", "我在本机CPU上从随机初始化训练了完整PromptIR，三个提示层均启用。完成20000次优化更新，本次单独测试20000步最终模型，与已完成的官方预训练模型评价区分。",
            "## 第2页：训练预算与曲线（约60秒）", "batch=1，128×128图块，AdamW，CPU 8线程。去噪、去雨、去雾分别更新6667、6667、6666次。每500步做小验证，共40轮。展示训练过程证据中的曲线；说明小验证每任务4个清晰场景，不能当作正式测试全集。16500步是小验证最佳模型，但这里测试20000步最终模型。",
            "## 第3页：正式测试与公平对照（约60秒）", f"使用CBSD68三种噪声共204次、Rain100L 100次、SOTS户外500次，合计804次。当前已完成{count}次。采用与官方预训练基线相同冻结顺序、全局噪声随机流、中心裁剪和指标函数。逐图重算输入和GT文件SHA，确认相同样本再比较。",
            "## 第4页：数字和图像（约80秒）", table(comparison_headers, comparison_rows),
            "展示同样本指标对照图，去噪、去雨、去雾各选一幅按固定顺序保留的代表图。若阶段版，只称“已测样本均值”，不说全集结果；输入与复原提升见汇报说明。",
            "## 第5页：结论和下一步（约60秒）", conclusion,
            "说明当前是有限预算、单seed实验，与官方发布权重存在训练预算和数据等差异；下一步根据独立验证考虑延长训练，并在相同预算下完成提示层消融。五任务、CDD-11另列实验。",
            "## 常见追问", "**20000次是不是20000轮？** 是20000次优化更新，每次一个图块。\n\n**为什么不用16500步最佳？** 本次主题是两万步最终模型，避免混用；16500步可另做明确标注的模型选择比较。\n\n**能否称复现论文训练指标？** 当前不能。随机初始化的有限CPU预算与原论文训练条件不同，本次报告实际质量与差距。\n\n**为何阶段比较不直接用官方804均值？** 未测样本分布可能不同，只用已经核验的同样本求均值，全集完成后再用全集对照。\n\n**怎样复核指标？** 使用对应清晰GT和未经PNG量化的float32 NPY，配合实验身份中的评价代码与协议；PNG供展示。"]
    atomic_text(root / "汇报提纲与讲稿.md", "\n\n".join(talk) + "\n")
    # 归档独立日志快照，避免把活跃运行输出当作已冻结证据。
    live_log = root / "运行输出.log"
    if live_log.is_file():
        atomic_text(root / "评价日志快照.log", read_bytes_shared(live_log).decode("utf-8", errors="replace"))
    small_files = []
    allowed_dirs = {"源码快照", "汇报对比图", "训练过程证据", "协议核查"}
    skipped_names = {"文件校验索引.csv", "汇报包文件清单.csv", "运行输出.log", "运行锁.json", "请求暂停.txt"}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() in (".npy", ".zip", ".临时", ".tmp") or path.name in skipped_names:
            continue
        relative = path.relative_to(root)
        if relative.parts[0] == "逐图结果" or path.stat().st_size > 30 * 1024 * 1024:
            continue
        if len(relative.parts) == 1 or relative.parts[0] in allowed_dirs:
            small_files.append(path)
            data["文件校验索引"].append({"类别": "汇报/小型证据", "文件路径": str(path), "SHA256": sha256(path),
                                          "字节数": path.stat().st_size, "核验方式": "本次重算SHA256"})
    data["文件校验索引"].append({"类别": "本报告生成源码", "文件路径": str(HERE), "SHA256": sha256(HERE),
                                 "字节数": HERE.stat().st_size, "核验方式": "本次重算SHA256"})
    write_csv(root / "文件校验索引.csv", data["文件校验索引"], ["类别", "文件路径", "SHA256", "字节数", "核验方式"])
    package = [(path, path.relative_to(root).as_posix()) for path in sorted(small_files)]
    package += [(root / "文件校验索引.csv", "文件校验索引.csv"), (HERE, "汇报工具/生成本机两万步测试汇报.py"),
                (HERE.with_name("文件共享读取.py"), "汇报工具/文件共享读取.py")]
    package_rows = [{"包内路径": name, "原文件路径": str(path), "字节数": path.stat().st_size} for path, name in package]
    write_csv(root / "汇报包文件清单.csv", package_rows, ["包内路径", "原文件路径", "字节数"])
    package.append((root / "汇报包文件清单.csv", "汇报包文件清单.csv"))
    temporary_zip = root / "汇报材料.zip.临时"
    with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path, name in package:
            # archive.write 默认打开方式缺少 DELETE 共享；活跃评价中也要允许替换。
            archive.writestr(name, read_bytes_shared(path))
    os.replace(temporary_zip, root / "汇报材料.zip")
    return {"汇报目录": str(root), "版本": version, "正式全集完成": full, "已完成": count, "目标": 804,
            "模型20000步身份核验通过": data["模型20000步身份核验通过"], "同样本公平对照数": data["同样本公平对照数"],
            "图表已生成": plotted, "汇报包文件数": len(package), "核验问题数": len(data["核验问题"]),
            "完成状态但核验失败": completion_failed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--结果目录", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--官方基线目录", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--自检", action="store_true", help="只核验现有进度、身份和同样本输出，不推理、不写任何文件")
    parser.add_argument("--重算全部SHA", action="store_true", help="额外重算已完成样本全部PNG和NPY的SHA256")
    parser.add_argument("--仅绘图", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.仅绘图:
        plot_comparison(args.结果目录.resolve())
    elif args.自检:
        result = analyse(args.结果目录, args.官方基线目录, args.重算全部SHA)
        print(json.dumps({k: result[k] for k in ("正式全集完成", "模型20000步身份核验通过", "已完成", "目标", "同样本公平对照数", "分组", "产物统计", "核验问题", "进度说明")}, ensure_ascii=False, indent=2))
        sys.exit(1 if result["核验问题"] else 0)
    else:
        result = report(args.结果目录, args.官方基线目录, args.重算全部SHA)
        print(json.dumps(result, ensure_ascii=False))
        sys.exit(2 if result["完成状态但核验失败"] else 0)
