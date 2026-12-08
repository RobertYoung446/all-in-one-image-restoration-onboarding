"""B/C完整测试的独立进度窗口；两分钟刷新，支持图像边界保存暂停和续测。"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk
import time

from 中文训练控制台 import shared_json, recorded_process_alive
from 执行BC完整测试 import ROOT, CONTROL, OUTPUTS, summary


class Window:
    def __init__(self, window):
        self.window = window
        window.title('B/C两万步模型完整测试 · 进度与暂停续测')
        window.geometry('960x640')
        window.minsize(800, 560)
        style = ttk.Style(window)
        style.theme_use('clam')
        style.configure('.', font=('Microsoft YaHei UI', -17))
        frame = ttk.Frame(window, padding=22)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='B/C最终两万步权重 · 各804次完整测试',
                  font=('Microsoft YaHei UI', -25, 'bold')).pack(anchor='w', pady=(0, 14))
        self.status = tk.StringVar()
        ttk.Label(frame, textvariable=self.status).pack(anchor='w', pady=8)
        self.bar = ttk.Progressbar(frame, maximum=1608)
        self.bar.pack(fill='x', pady=(0, 15))
        actions = ttk.Frame(frame)
        actions.pack(fill='x', pady=10)
        self.resume_button = ttk.Button(actions, text='开始 / 继续B、C完整测试', command=self.resume)
        self.pause_button = ttk.Button(actions, text='保存并暂停整批', command=self.pause)
        for button in (self.resume_button, self.pause_button,
                       ttk.Button(actions, text='立即刷新', command=self.refresh),
                       ttk.Button(actions, text='打开结果目录', command=lambda: os.startfile(str(CONTROL.parent)))):
            button.pack(side='left', padx=(0, 10))
        self.text = tk.Text(frame, wrap='word', font=('Microsoft YaHei UI', -17), padx=12, pady=12)
        self.text.pack(fill='both', expand=True)
        ttk.Label(frame, text='每两分钟刷新。暂停在当前图像保存后生效；继续会核验并保留已完成结果。\n关闭此窗口后测试继续；需要停止计算时请先点击“保存并暂停整批”。',
                  wraplength=880).pack(anchor='w', pady=(12, 0))
        self.refresh()
        window.after(120000, self.periodic)

    def active(self, state):
        child = {'进程PID': state.get('子进程PID'), '开始Unix时间': state.get('子进程开始Unix时间')}
        return recorded_process_alive(state) or recorded_process_alive(child)

    def refresh(self):
        try:
            state = shared_json(CONTROL / '批次状态.json') or {}
            groups = summary()
            done = sum(int(v.get('已完成') or 0) for v in groups.values())
            active = self.active(state)
            label = state.get('状态', '尚未开始')
            if not active and label in ('进行中', '启动中', '正在保存并暂停'):
                label = '进程已退出，可从已保存结果继续；详情见日志'
            self.status.set(f'{label}    {done:,} / 1,608    当前：{state.get("当前组别") or "无"}')
            self.bar['value'] = done
            self.resume_button.configure(state='disabled' if active or state.get('状态') == '全部完成' else 'normal')
            self.pause_button.configure(state='normal' if active else 'disabled')
            lines = []
            for group, data in groups.items():
                remaining = data.get('预计剩余秒')
                estimate = f'{float(remaining)/3600:.2f}小时' if remaining is not None else '待测速'
                lines += [f'{group}组：{data.get("状态")}；{data.get("已完成",0)} / 804',
                          f'当前评价组：{data.get("当前组别", "暂无")}；预计剩余：{estimate}',
                          f'结果：{OUTPUTS[group]}', '']
            lines += [f'批次状态：{CONTROL / "批次状态.json"}',
                      '顺序：B组完整测试及核验 → C组完整测试及核验 → 汇总ABC报告。',
                      '提示设置：B仅深层[3]，C仅浅层[1]；训练权重和A结果保持原样。',
                      f'刷新时间：{time.strftime("%Y-%m-%d %H:%M:%S")}']
            if state.get('错误'):
                lines.append('错误：' + str(state['错误']))
            self.text.configure(state='normal')
            self.text.delete('1.0', 'end')
            self.text.insert('1.0', '\n'.join(lines))
            self.text.configure(state='disabled')
        except Exception as error:
            self.status.set('状态读取暂未成功：' + str(error))

    def periodic(self):
        self.refresh()
        self.window.after(120000, self.periodic)

    def pause(self):
        try:
            CONTROL.mkdir(parents=True, exist_ok=True)
            (CONTROL / '请求暂停.txt').write_text('用户请求保存并暂停B/C整批测试。', encoding='utf-8')
            state = shared_json(CONTROL / '批次状态.json') or {}
            current = state.get('当前组别')
            if current in OUTPUTS:
                OUTPUTS[current].mkdir(parents=True, exist_ok=True)
                (OUTPUTS[current] / '请求暂停.txt').write_text('用户请求：当前图像保存后暂停。', encoding='utf-8')
            self.refresh()
            self.window.after(2000, self.refresh)
        except Exception as error:
            messagebox.showerror('暂停请求失败', str(error), parent=self.window)

    def resume(self):
        try:
            state = shared_json(CONTROL / '批次状态.json') or {}
            if self.active(state):
                self.refresh()
                return
            interpreter = state.get('解释器', 'E:/Anaconda3/envs/promptir310/python.exe')
            env = os.environ.copy()
            env.update({'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8'})
            subprocess.Popen([interpreter, '-u', str(ROOT / '运行脚本/执行BC完整测试.py'), '--继续'],
                             cwd=str(ROOT), env=env,
                             creationflags=(subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == 'nt' else 0)
            self.resume_button.configure(state='disabled')
            self.window.after(2000, self.refresh)
        except Exception as error:
            messagebox.showerror('无法继续', str(error), parent=self.window)


if __name__ == '__main__':
    window = tk.Tk()
    Window(window)
    window.mainloop()
