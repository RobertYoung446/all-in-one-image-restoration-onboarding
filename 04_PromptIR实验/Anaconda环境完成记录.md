# Anaconda 环境完成记录

核查时间：2026-10-08 17:44:04 北京时间。

**Anaconda 发行版和独立 Python 3.10 训练核心环境已创建完成，完整 PromptIR 的 128×128 前向检查通过。第一段 A 仍使用原来已经验证的环境；本次没有启动任何新的训练，新环境供后续段使用。**

| 项目 | 实际情况 |
|---|---|
| Anaconda 发行版 | 2026.07-1，完整 Windows 发行版安装；base Python 3.14.6 |
| conda | 26.5.3，实际使用本发行版的 conda 创建环境 |
| 训练 Python | 3.10.21，独立环境内部名称 promptir310 |
| PyTorch / NumPy | 2.12.0 CPU / 2.2.6 |
| 图像指标与绘图 | scikit-image 0.25.2 / matplotlib-base 3.10.9 / Pillow |
| 小依赖 | einops 0.8.2、requests 2.34.2、gdown 6.4.1、remotezip 0.12.6 |
| 模型检查 | 35,592,263 参数的完整官方 PromptIR；严格载入官方 checkpoint；输入/输出均 1×3×128×128，输出均有限值，PASS |
| 加载及前向实测 | 3.172 秒，包含加载；不是反向训练步耗时 |
| CUDA | 不可用，本机仍使用 CPU |

日常中文入口：`C:\Users\ThinkBook\Desktop\AllinOne\Anaconda环境\envs\图像复原训练\python.exe`。

资源中文入口：`E:\图像复原实验资源\Anaconda环境\envs\图像复原训练\python.exe`。

内部技术路径：`E:\Anaconda3\envs\promptir310`。通过中文 Junction 入口启动解释器和导入 PyTorch 已实际验证，用户可继续从项目中文目录寻找。

## 创建与兼容处理

完整安装包来自[Anaconda 官方下载归档](https://repo.anaconda.com/archive/)，文件为 Anaconda3-2026.07-1-Windows-x86_64.exe。官方 SHA256 为 `b545f4bd8ab3bf32d99002a0779a887668ebfe479ee32ecbf060375670d5ee09`，本地核验完全相同；Authenticode 数字签名为 Valid，发布者为 Anaconda, Inc.。静默安装使用 JustMe、AddToPath=0、RegisterPython=0；参数依据[官方 conda Windows 安装说明](https://docs.conda.io/projects/conda/en/latest/user-guide/install/windows.html)。

最初尝试完整克隆原 ir-basics 环境：补齐新 E 盘缓存中 tensorboard 和 libhwloc 缺失的归档文件后，209 包缓存路径校验通过。但后台 helper 将 CONDA_SHLVL 留为空字符串，gdk-pixbuf 的安装脚本调用 conda activate 时执行 int('') 报错，事务已回滚。起初怀疑中文 prefix，完整错误栈已经排除了把该推测作为结论的依据。现已把 helper 的层级变量修正为 0，conda info 重新运行成功；当前使用 ASCII 内部路径和中文目录入口。

最终由 Anaconda 的 conda 按原环境精确版本展开当前训练与评价所需的依赖闭包，使用本地缓存和显式清单离线创建 121 个核心包，再离线安装小依赖。核心环境包含 PyTorch、NumPy、Pillow、scikit-image、matplotlib-base 等。OpenCV/Qt/GTK GUI 包不在本环境中；当前冻结的 PromptIR CPU 训练、指标与图像适配使用 Pillow 等核心依赖。原环境仍保留，既有 OpenCV 入门脚本可继续在那里运行。没有跳过 conda 文件校验，也没有覆盖原缓存或原环境。

## 磁盘和原环境

安装、核心环境、E 盘修复缓存、安装包与安装日志一并统计：按 NTFS 文件标识去重的内容大小约 **8.71 GiB**；按 4096 字节簇估算文件分配约 **9.09 GiB**，低于本次 20 GB 追加上限。统计不含原环境、实验数据、模型权重，也不含目录/MFT 额外开销。含硬链接重复的逻辑文件大小不可当作实际新增磁盘大小。

安装前后 User PATH、Machine PATH 和默认 Python 注册键比较均未改变。没有卸载、删除或覆盖原 Miniforge/venv。原先训练与评价的历史元数据保持原解释器记录，不能把它们改称在新 Anaconda 环境中运行。

## 可复核证据

完整结构化结果：[Anaconda环境完成记录.json](C:/Users/ThinkBook/Desktop/AllinOne/04_PromptIR实验/Anaconda环境完成记录.json)。

详细日志均保存在 `E:\图像复原实验资源\Anaconda安装记录`：下载核验.json、安装包签名.json、安装结果.json、训练核心显式包清单.txt、训练核心依赖闭包.json、核心环境创建日志.txt、新环境模型检查.json、训练环境包清单.json、默认环境保持检查.json、Anaconda磁盘占用实测.json。
