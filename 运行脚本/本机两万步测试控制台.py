"""两万步最终权重的独立测试窗口，复用经过暂停续跑验证的控制组件。"""
import argparse
import json
import os
from pathlib import Path
import sys
import tkinter as tk

from 论文复现控制台 import Console, ROOT

DEFAULT = Path('E:/图像复原实验资源/本机两万步模型测试/2026年10月12日_A组20000步_完整评价')


def launch_settings(output):
    saved = output / '实验身份.json'
    identity = json.loads(saved.read_text(encoding='utf-8-sig')) if saved.exists() else {}
    interpreter = identity.get('运行环境身份', {}).get('解释器', str(Path(sys.executable).resolve()))
    if not Path(interpreter).is_file():
        raise FileNotFoundError(f'原测试解释器不存在：{interpreter}')
    command = [interpreter, '-u', str(ROOT / '运行脚本/本机两万步完整评价.py'),
               '--结果目录', str(output), '--线程', str(identity.get('线程', 8)),
               '--数量', str(identity.get('数量限制', 0)),
               '--完成后脚本', str(ROOT / '运行脚本/生成本机两万步测试汇报.py')]
    if identity:
        command.append('--继续')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    # 自训练权重位于多层目录，资源根目录不能从权重父目录层数推断。
    env['IR_RESOURCE_ROOT'] = 'E:/图像复原实验资源'
    return command, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--结果目录', default=str(DEFAULT))
    parser.add_argument('--开始测试', action='store_true', help='本次打开后开始或继续；普通双击只查看')
    args = parser.parse_args()
    window = tk.Tk()
    console = Console(window, Path(args.结果目录), launcher=launch_settings,
                      title='本机两万步模型测试 · 可暂停续跑',
                      heading='本机两万步模型正式测试',
                      model_note='本轮使用A组最终20000步自训练权重；与官方预训练结果单独保存并对照。')
    if args.开始测试:
        window.after(500, console.resume)
    window.mainloop()


if __name__ == '__main__':
    main()
