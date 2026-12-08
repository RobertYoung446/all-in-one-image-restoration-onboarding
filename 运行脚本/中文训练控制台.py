"""中文手动训练窗口。普通 Python 源码；启动窗口不会启动训练。

训练沿用手动训练入口.py；本窗口只读取进度、启动入口并写入暂停请求。
不传时间截止，不修改模型/数据/配置/断点，不改变杀毒软件设置。
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from tkinter import messagebox, ttk
import uuid


ROOT = Path(__file__).absolute().parent.parent
PYTHON = ROOT / 'Anaconda环境/envs/图像复原训练/python.exe'
RUNNER = ROOT / '运行脚本/手动训练入口.py'
STAGE_PLAN = ROOT / '05_实验结果/配置/提示层消融_阶段计划.json'
RECORDS = ROOT / '05_实验结果/记录'
CONTROL = RECORDS / '手动训练控制'
CONTROLLER = CONTROL / '手动控制状态.json'
CONTROL_LOCK = CONTROL / '手动控制独占锁.json'
PAUSE = CONTROL / '暂停请求.json'
LOGS = ROOT / '运行日志/手动训练'
WEIGHTS = ROOT / '模型权重/正式分段训练'
TEST_OUTPUT = RECORDS / '控制台重写'
REFRESH_MS = 120_000
PENDING_MS = 2_000
EXPERIMENTS = (
    ('A 组：全部提示层（1、2、3）', '正式训练_A_全部提示'),
    ('B 组：仅深层提示（3）', '正式训练_B_仅深层提示'),
    ('C 组：仅浅层提示（1）', '正式训练_C_仅浅层提示'),
)
BUSY_STATES = {'启动中', '运行中', '暂停请求已接收'}
SAFE_END_STATES = {'暂停已保存', '预算训练结束'}


def shared_text(path: Path) -> str:
    """短时共享读取，允许 Windows 生产者原子替换正在读取的文件。"""
    path = Path(path)
    if os.name != 'nt':
        return path.read_text(encoding='utf-8-sig')
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32,
                                  ctypes.c_uint32, ctypes.c_void_p,
                                  ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0x1 | 0x2 | 0x4,
                                None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(fd, 'r', encoding='utf-8-sig') as stream:
        return stream.read()


def shared_json(path: Path) -> dict | None:
    try:
        value = json.loads(shared_text(path))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f'状态文件不是 JSON 对象：{path}')
    return value


def atomic_json(path: Path, value: dict) -> None:
    """UTF-8 明文 JSON；先完整保存临时文件，再有限重试原子替换。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.临时')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1., 1., 1.)
        for attempt in range(len(delays) + 1):
            try:
                os.replace(temporary, path)
                return
            except PermissionError as error:
                if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        temporary.unlink(missing_ok=True)


def pid_alive(pid: int | None) -> bool:
    if not pid or int(pid) <= 0:
        return False
    if os.name != 'nt':
        try:
            os.kill(int(pid), 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, 0, int(pid))
    if not handle:
        return ctypes.get_last_error() == 5
    try:
        code = ctypes.c_uint32()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        kernel.CloseHandle(handle)


def process_created_at(pid: int | None) -> float | None:
    """Windows 进程创建时间；查询失败返回未知，避免误认已安全退出。"""
    if os.name != 'nt' or not pid or int(pid) <= 0:
        return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    kernel.GetProcessTimes.restype = ctypes.c_int
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, 0, int(pid))
    if not handle:
        return None
    try:
        values = [ctypes.c_uint64() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in values)):
            return None
        # FILETIME 为自 1601 年开始的 100ns 计数，转换为 Unix 秒。
        return (values[0].value - 116_444_736_000_000_000) / 10_000_000
    finally:
        kernel.CloseHandle(handle)


def recorded_process_alive(state: dict | None) -> bool:
    """PID 与记录时间共同识别进程，不把复用 PID 的其它程序当成训练。"""
    if not state or not pid_alive(state.get('进程PID')):
        return False
    reference = None
    for key in ('开始Unix时间', '创建Unix时间', '本段开始Unix时间', '更新Unix时间'):
        try:
            value = float(state.get(key))
        except (ValueError, TypeError):
            continue
        if math.isfinite(value) and value > 0:
            reference = value
            break
    if reference is None:
        return True
    created = process_created_at(state.get('进程PID'))
    # 访问失败保持保守；1ms 余量容纳浮点 FILETIME 转换精度。
    return created is None or created <= reference + 0.001


class WindowMutex:
    """与旧窗口使用相同工作区互斥名；Windows 内核会在退出时释放。"""
    def __init__(self):
        self.handle = None
        self.kernel = None

    def acquire(self) -> bool:
        if os.name != 'nt':
            return True
        digest = hashlib.sha256(str(ROOT).lower().encode('utf-8')).hexdigest()[:16].upper()
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        self.kernel.CreateMutexW.restype = ctypes.c_void_p
        self.kernel.ReleaseMutex.argtypes = [ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        ctypes.set_last_error(0)
        self.handle = self.kernel.CreateMutexW(None, 1, 'Local\\PromptIRManualControl_' + digest)
        error = ctypes.get_last_error()
        if not self.handle:
            raise ctypes.WinError(error)
        if error == 183:
            self.kernel.CloseHandle(self.handle)
            self.handle = None
            return False
        return True

    def release(self) -> None:
        if self.handle:
            self.kernel.ReleaseMutex(self.handle)
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def config_path(name: str) -> Path:
    return ROOT / '05_实验结果/配置' / (name + '.json')


class StagePlanError(ValueError):
    """阶段计划有误时禁止开始，但继续允许安全暂停已有进程。"""


def stage_target(name: str, cfg: dict, path: Path | None = None) -> int | None:
    """阶段目标独立于冻结的训练配置；缺失计划时沿用原完整预算。"""
    path = STAGE_PLAN if path is None else Path(path)
    try:
        plan = shared_json(path)
        if plan is None:
            return None
        if type(plan.get('格式版本')) is not int or plan['格式版本'] != 1:
            raise ValueError('格式版本必须为整数 1')
        goals = plan.get('实验阶段目标')
        if not isinstance(goals, dict):
            raise ValueError('实验阶段目标必须为 JSON 对象')
        required = {EXPERIMENTS[1][1], EXPERIMENTS[2][1]}
        if not required.issubset(goals):
            raise ValueError('提示层消融阶段计划必须同时列出 B 组和 C 组目标；缺失时不会退回完整预算')
        known = {experiment for _, experiment in EXPERIMENTS}
        for experiment, target in goals.items():
            if experiment not in known:
                raise ValueError(f'未知实验编号：{experiment}')
            if type(target) is not int or target < 1:
                raise ValueError(f'{experiment} 的阶段目标必须为正整数')
            experiment_cfg = cfg if experiment == name else shared_json(config_path(experiment))
            if not experiment_cfg or experiment_cfg.get('实验编号') != experiment:
                raise ValueError(f'{experiment} 的原始配置缺失或编号不匹配')
            complete = experiment_cfg.get('总训练步数')
            if type(complete) is not int or complete < 1 or target > complete:
                raise ValueError(f'{experiment} 的阶段目标 {target} 超出有效原始训练预算 {complete}')
        return goals.get(name)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise StagePlanError(f'阶段计划无效，已禁止开始训练：{path}\n{error}') from error


def saved_progress(name: str, training: dict) -> int:
    """按最后保存的步数计算追加量，避免把一次点击误当作新的完整阶段。"""
    value = training.get('最后断点步数')
    if value is None:
        if training.get('实际训练步数') or (WEIGHTS / name / '最新断点.pth').is_file():
            raise RuntimeError('已有训练或断点，但无法确认已保存步数；请检查本组运行状态。')
        return 0
    if type(value) is not int or value < 0:
        raise RuntimeError('最后断点步数无效，不能计算本次追加训练量。')
    checkpoint = training.get('最后断点')
    if value and (not checkpoint or not Path(checkpoint).is_file()):
        raise RuntimeError('已保存步数对应的断点文件不存在，不能开始续训。')
    return value


def launch_arguments(name: str, token: str, segment: str,
                     additional_steps: int | None = None) -> list[str]:
    arguments = [str(PYTHON), '-u', str(RUNNER), '--配置', str(config_path(name)),
                 '--控制令牌', token, '--控制目录', str(CONTROL), '--实验段名', segment]
    if additional_steps is not None:
        if type(additional_steps) is not int or additional_steps < 1:
            raise ValueError('本次追加训练步数必须为正整数')
        arguments += ['--本段步数', str(additional_steps)]
    return arguments


def read_record(name: str) -> tuple[dict, dict]:
    directory = RECORDS / name
    status = shared_json(directory / '运行状态.json') or {}
    try:
        source = shared_text(directory / '训练日志.csv')
    except FileNotFoundError:
        source = ''
    last = {}
    if source:
        rows = source.splitlines()
        if len(rows) >= 2:
            last = next(csv.DictReader(io.StringIO(rows[0] + '\n' + rows[-1] + '\n')), {})
    return status, last


def text_value(value, default: str = '暂无') -> str:
    return default if value is None or str(value) == '' else str(value)


def number_value(value, digits: int = 3) -> str:
    if value is None:
        return '暂无'
    return f'{float(value):.{digits}f}'


def local_time(value) -> str:
    return '暂无' if value is None else dt.datetime.fromtimestamp(float(value)).strftime('%Y-%m-%d %H:%M:%S')


def pause_value(state: dict) -> dict:
    for key in ('控制令牌', '进程PID', '实验编号'):
        if not state.get(key):
            raise RuntimeError('当前控制记录不完整，暂停请求尚未发送。请刷新状态。')
    return {'控制令牌': state['控制令牌'], '进程PID': int(state['进程PID']),
            '实验编号': state['实验编号'], '请求Unix时间': time.time()}


def saved_and_exited(state: dict | None) -> bool:
    """只有完整断点和进程退出同时确认，才能报告安全暂停完成。"""
    if (not state or state.get('状态') not in SAFE_END_STATES
            or int(state.get('进程PID') or 0) <= 0 or recorded_process_alive(state)):
        return False
    step = state.get('实际训练步数')
    checkpoint_step = state.get('最后断点步数')
    checkpoint = state.get('断点')
    return (step is not None and checkpoint_step == step and bool(checkpoint)
            and Path(checkpoint).is_file())


class TrainingWindow:
    def __init__(self, window: tk.Tk):
        self.window = window
        self.launch_state = None
        self.launch_process = None
        self.pending_pause = None
        self.close_after_pause = False
        self.last_action = ''
        self.controller = None
        self.controlled = None
        self.is_busy = False
        self.selected_name = EXPERIMENTS[0][1]
        self.pending_timer = None
        self.regular_timer = None
        self.read_error = None
        self.stage_error = None
        self.stage_goal = None
        self.window.title('图像复原实验 · 中文训练控制台')
        width = min(1020, max(600, self.window.winfo_screenwidth() - 70))
        height = min(735, max(480, self.window.winfo_screenheight() - 120))
        left = max(0, (self.window.winfo_screenwidth() - width) // 2)
        top = max(0, (self.window.winfo_screenheight() - height) // 2 - 15)
        self.window.geometry(f'{width}x{height}+{left}+{top}')
        self.window.minsize(min(960, width), min(680, height))
        self.window.configure(bg='#edf2f7')
        self.window.protocol('WM_DELETE_WINDOW', self.close)
        self.style = ttk.Style(self.window)
        self.style.theme_use('clam')
        # 使用像素字号；高 DPI 屏幕上仍让按钮文字完整可见。
        self.style.configure('.', font=('Microsoft YaHei UI', -16))
        self.style.configure('TFrame', background='#edf2f7')
        self.style.configure('TLabel', background='#edf2f7', foreground='#24364b')
        self.style.configure('Heading.TLabel', font=('Microsoft YaHei UI', -29, 'bold'))
        self.style.configure('State.TLabel', font=('Microsoft YaHei UI', -21, 'bold'))
        self.style.configure('TButton', padding=(9, 9), background='#ffffff')
        self.style.configure('Start.TButton', background='#d9eadf')
        self.style.configure('Pause.TButton', background='#fff0d4')
        self.style.configure('Horizontal.TProgressbar', background='#36875c', troughcolor='#dce5ef')

        main = ttk.Frame(window, padding=(24, 18, 24, 15))
        main.grid(row=0, column=0, sticky='nsew')
        window.rowconfigure(0, weight=1)
        window.columnconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(6, weight=1)
        ttk.Label(main, text='由你决定开始与暂停', style='Heading.TLabel').grid(row=0, sticky='w')
        ttk.Label(main, text='暂停会完成当前一步或本次验证，保存断点后释放训练资源。',
                  padding=(0, 7, 0, 14)).grid(row=1, sticky='w')
        choose = ttk.Frame(main)
        choose.grid(row=2, sticky='ew', pady=(0, 14))
        ttk.Label(choose, text='选择实验：').pack(side='left', padx=(0, 8))
        self.selector = ttk.Combobox(choose, values=[label for label, _ in EXPERIMENTS],
                                     state='readonly', width=38, font=('Microsoft YaHei UI', -16))
        self.selector.current(0)
        self.selector.pack(side='left')
        self.selector.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        ttk.Label(choose, text='CPU 训练 · 128 × 128 · 批大小 1').pack(side='right')
        actions = ttk.Frame(main)
        actions.grid(row=3, sticky='ew', pady=(0, 18))
        for column in range(5):
            actions.columnconfigure(column, weight=1)
        self.start_button = ttk.Button(actions, text='开始 / 继续训练', style='Start.TButton', command=self.start)
        self.pause_button = ttk.Button(actions, text='保存并暂停', style='Pause.TButton', command=self.request_pause)
        self.refresh_button = ttk.Button(actions, text='立即刷新', command=self.refresh)
        self.log_button = ttk.Button(actions, text='打开日志目录', command=lambda: self.open_directory(LOGS))
        self.weight_button = ttk.Button(actions, text='打开权重目录', command=self.open_weights)
        for column, button in enumerate((self.start_button, self.pause_button, self.refresh_button,
                                         self.log_button, self.weight_button)):
            button.grid(row=0, column=column, sticky='ew', padx=(0 if column == 0 else 8, 0))
        self.status = tk.StringVar(value='正在读取已保存的进度……')
        ttk.Label(main, textvariable=self.status, style='State.TLabel').grid(row=4, sticky='w', pady=(0, 9))
        self.progress = ttk.Progressbar(main, maximum=100, mode='determinate')
        self.progress.grid(row=5, sticky='ew', pady=(0, 15))
        panel = ttk.Frame(main)
        panel.grid(row=6, sticky='nsew')
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)
        self.details = tk.Text(panel, wrap='word', font=('Microsoft YaHei UI', -16),
                               bg='white', fg='#25364a', relief='flat', borderwidth=0,
                               padx=14, pady=11, spacing1=2, spacing3=3, height=15)
        self.details.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(panel, command=self.details.yview)
        scrollbar.grid(row=0, column=1, sticky='ns')
        self.details.configure(yscrollcommand=scrollbar.set)
        self.footer = tk.StringVar(value='自动每 2 分钟刷新；按钮操作后短暂检查状态。打开窗口不会自动训练。')
        ttk.Label(main, textvariable=self.footer, wraplength=940,
                  padding=(0, 12, 0, 0)).grid(row=7, sticky='ew')
        self.refresh()

    @staticmethod
    def matching(left: dict | None, right: dict | None) -> bool:
        return bool(left and right and all(left.get(key) == right.get(key)
                    for key in ('控制令牌', '进程PID', '实验编号')))

    def set_details(self, text: str) -> None:
        self.details.configure(state='normal')
        self.details.delete('1.0', 'end')
        self.details.insert('1.0', text)
        self.details.configure(state='disabled')

    def begin_timer(self) -> None:
        self.regular_timer = self.window.after(REFRESH_MS, self.regular_refresh)

    def regular_refresh(self) -> None:
        self.regular_timer = None
        self.refresh()
        self.begin_timer()

    def schedule_pending(self) -> None:
        if self.pending_timer is None:
            self.pending_timer = self.window.after(PENDING_MS, self.pending_refresh)

    def pending_refresh(self) -> None:
        self.pending_timer = None
        self.refresh()

    def refresh(self) -> bool:
        try:
            self.controller = shared_json(CONTROLLER)
            lock = shared_json(CONTROL_LOCK)
            controller_live = (self.controller if self.controller and
                               self.controller.get('状态') in BUSY_STATES | SAFE_END_STATES | {'失败'} and
                               recorded_process_alive(self.controller) else None)
            launch_live = self.launch_state if recorded_process_alive(self.launch_state) else None
            if controller_live and self.matching(controller_live, self.launch_state):
                self.launch_state = None
                launch_live = None
            if self.launch_state and not launch_live:
                if self.launch_process is not None and self.launch_process.poll() not in (None, 0):
                    self.last_action = '启动入口已退出；请打开日志目录查看原因。'
                self.launch_state = None
            self.controlled = controller_live or launch_live
            records = {name: read_record(name) for _, name in EXPERIMENTS}
            external = next((status for status, _ in records.values()
                             if status.get('状态') == '运行中' and recorded_process_alive(status)), None)
            lock_live = lock if recorded_process_alive(lock) else None
            self.is_busy = bool(self.controlled or external or lock_live)
            running_name = (self.controlled or external or {}).get('实验编号')
            if running_name:
                for index, (_, name) in enumerate(EXPERIMENTS):
                    if name == running_name:
                        self.selector.current(index)
            self.selected_name = EXPERIMENTS[max(0, self.selector.current())][1]
            training, last_row = records[self.selected_name]
            cfg = shared_json(config_path(self.selected_name))
            if not cfg or cfg.get('实验编号') != self.selected_name:
                raise RuntimeError('实验配置缺失或实验编号不匹配。')
            total = int(training.get('总训练步数') or cfg['总训练步数'])
            step = int(training.get('实际训练步数') or 0)
            self.stage_error = None
            try:
                self.stage_goal = stage_target(self.selected_name, cfg)
            except StagePlanError as error:
                self.stage_goal = None
                self.stage_error = error
            if self.stage_goal is not None and not self.is_busy:
                # 进程异常退出时实时进度可能高于断点；阶段续训按已保存进度显示和计算。
                step = saved_progress(self.selected_name, training)
            goal = self.stage_goal if self.stage_goal is not None else total
            remaining = max(0, goal - step)
            current_controller = (self.controller if self.controller and
                                  self.controller.get('实验编号') == self.selected_name else None)
            if self.controlled:
                label = self.controlled.get('状态', '启动中')
                if label in SAFE_END_STATES | {'失败'}:
                    label = '正在完成保存与退出，请稍候'
            elif external:
                label = '已有训练进程运行中'
            elif lock_live:
                label = '训练入口正在启动；请稍候'
            elif current_controller:
                label = current_controller.get('状态', '等待开始')
                if label in BUSY_STATES:
                    label = '进程已退出；从已保存断点继续，详情见日志'
                elif label in SAFE_END_STATES and not saved_and_exited(current_controller):
                    label = '进程已退出；完整断点未确认，请检查日志'
            elif training.get('状态') == '分段暂停':
                label = '暂停已保存'
            elif training.get('状态') == '运行中':
                label = '进程已退出；从已保存断点继续，详情见日志'
            else:
                label = training.get('状态') or '尚未开始，点击开始训练'
            if self.pending_pause and self.is_busy:
                label = '正在保存并暂停，请等待完成'
            if controller_live and controller_live.get('状态') == '暂停请求已接收':
                self.pending_pause = self.pending_pause or controller_live.copy()
                label = '正在保存并暂停，请等待完成'
            if self.stage_error:
                label = '阶段计划无效，开始训练已禁用'
            elif self.stage_goal is not None and not self.is_busy and step >= goal:
                label = '提示层消融阶段目标已完成'
            denominator = '阶段计划待修正' if self.stage_error else f'{goal:,} 步'
            self.status.set(f'{label}    |    {step:,} / {denominator}')
            self.progress['value'] = min(100, max(0, step * 100 / goal)) if goal else 0
            self.start_button.configure(state='normal' if not self.is_busy and step < goal
                                        and not self.stage_error else 'disabled')
            can_pause = self.controlled and self.controlled.get('状态', '启动中') in BUSY_STATES and not self.pending_pause
            self.pause_button.configure(state='normal' if can_pause else 'disabled')
            self.selector.configure(state='disabled' if self.is_busy else 'readonly')
            active = self.controlled or external or lock_live
            process_text = f'PID {active["进程PID"]}' if active else '无活动训练进程'
            checkpoint = training.get('最后断点')
            failure = (current_controller or {}).get('错误', '')
            average_seconds = training.get('平均每步秒')
            estimated_seconds = remaining * float(average_seconds) if average_seconds is not None else None
            if self.stage_error:
                budget_line = '当前阶段：计划无效；修正前禁止开始训练，仍可保存并暂停。'
                estimate_line = '阶段剩余与训练耗时估计：等待有效计划。'
            elif self.stage_goal is not None:
                budget_line = (f'当前消融阶段目标：{goal:,} 步；原配置完整计划：{total:,} 步。'
                               '保留原学习率轨迹，达到阶段目标会保存并暂停。')
                estimate_line = (f'阶段剩余：{remaining:,} 步；预计纯训练耗时：'
                                 f'{number_value(estimated_seconds / 3600 if estimated_seconds is not None else None, 2)} 小时'
                                 '（不含验证、保存与手动暂停）。')
            else:
                budget_line = f'当前完整训练预算：{total:,} 步。'
                estimate_line = (f'剩余：{remaining:,} 步；预计纯训练耗时：'
                                 f'{number_value(estimated_seconds / 3600 if estimated_seconds is not None else None, 2)} 小时'
                                 '（不含验证、保存与手动暂停）。')
            lines = [
                f'实验：{self.selected_name}',
                budget_line,
                estimate_line,
                f'进程：{process_text}',
                '设备：CPU FP32；图块 128 × 128；批大小 1',
                f'最后 L1 损失：{number_value(last_row.get("L1损失"), 6)}；对应步数：{text_value(last_row.get("步数"))}',
                f'平均每步：{number_value(training.get("平均每步秒"))} 秒',
                f'验证最佳平均 PSNR：{number_value(training.get("验证最佳按任务平均PSNR"), 4)}；最后验证步数：{text_value(training.get("最后验证步数"))}',
                f'最后断点步数：{text_value(training.get("最后断点步数"))}',
                f'断点保存时间：{local_time(training.get("最后断点Unix时间"))}',
                f'最后断点：{text_value(checkpoint)}',
                f'手动训练日志：{text_value((current_controller or {}).get("日志文件"), "尚无本组手动训练日志")}',
                f'状态刷新：{dt.datetime.now():%Y-%m-%d %H:%M:%S}',
                '暂停后再开始，将恢复模型、优化器与已保存步数，并重新计算到阶段目标的剩余步数。',
            ]
            if self.stage_error:
                lines.append(str(self.stage_error))
            if failure:
                lines.append('错误：' + str(failure))
            if self.last_action:
                lines.append(self.last_action)
            self.set_details('\n'.join(lines))
            self.read_error = self.stage_error
            if self.launch_state or self.pending_pause or (controller_live and controller_live.get('状态') != '运行中'):
                self.schedule_pending()
            if not self.is_busy and self.pending_pause:
                request = self.pending_pause
                self.pending_pause = None
                safely_saved = self.matching(request, self.controller) and saved_and_exited(self.controller)
                if self.close_after_pause:
                    self.close_after_pause = False
                    if safely_saved:
                        self.destroy()
                    else:
                        messagebox.showerror('暂停结果需要检查', '训练进程已退出，但未确认安全保存。请查看日志与最后断点。', parent=self.window)
            return True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            self.read_error = error
            self.start_button.configure(state='disabled')
            self.pause_button.configure(state='disabled')
            self.status.set('状态读取暂未成功，请点击立即刷新或等待下次刷新')
            self.set_details(str(error))
            if self.launch_state or self.pending_pause:
                self.schedule_pending()
            return False

    def start(self) -> None:
        try:
            if not self.refresh():
                return
            if self.stage_error:
                raise self.stage_error
            if self.is_busy or str(self.start_button['state']) == 'disabled':
                return
            for path in (PYTHON, RUNNER, config_path(self.selected_name)):
                if not path.is_file():
                    raise FileNotFoundError(f'找不到已配置的文件：{path}')
            CONTROL.mkdir(parents=True, exist_ok=True)
            token = uuid.uuid4().hex
            segment = '手动训练_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S')
            env = os.environ.copy()
            env['PYTHONUTF8'] = '1'
            cfg = shared_json(config_path(self.selected_name))
            target = stage_target(self.selected_name, cfg)
            additional_steps = None
            if target is not None:
                training, _ = read_record(self.selected_name)
                additional_steps = target - saved_progress(self.selected_name, training)
                if additional_steps <= 0:
                    self.refresh()
                    return
            # 普通 Python 进程，参数为明文列表；独立可见控制台避免误关启动窗影响训练。
            flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NEW_CONSOLE) if os.name == 'nt' else 0
            self.launch_process = subprocess.Popen(launch_arguments(self.selected_name, token, segment, additional_steps),
                                                   cwd=str(ROOT), env=env, creationflags=flags)
            self.launch_state = {'状态': '启动中', '控制令牌': token,
                                 '进程PID': self.launch_process.pid, '实验编号': self.selected_name,
                                 '开始Unix时间': time.time()}
            self.last_action = '已发送开始请求；训练加载与断点恢复期间请稍候。'
            if target is not None:
                self.last_action += f' 本次最多追加 {additional_steps:,} 步，到当前阶段目标 {target:,} 步保存暂停。'
            self.refresh()
            self.schedule_pending()
        except (OSError, ValueError, RuntimeError) as error:
            messagebox.showerror('无法开始训练', str(error), parent=self.window)

    def request_pause(self) -> None:
        try:
            if not self.refresh():
                raise RuntimeError('训练状态读取失败，暂停请求尚未发送。')
            if not self.controlled or not recorded_process_alive(self.controlled):
                raise RuntimeError('没有可控制的手动训练进程。请点击立即刷新。')
            request = pause_value(self.controlled)
            atomic_json(PAUSE, request)
            self.pending_pause = request
            self.last_action = '暂停请求已发送；等待当前一步或本次验证完成并保存完整断点。'
            self.refresh()
            self.schedule_pending()
        except (OSError, ValueError, RuntimeError) as error:
            self.close_after_pause = False
            messagebox.showerror('暂停请求未发送', str(error), parent=self.window)

    def open_directory(self, path: Path) -> None:
        try:
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))
        except OSError as error:
            messagebox.showerror('无法打开目录', str(error), parent=self.window)

    def open_weights(self) -> None:
        selected = WEIGHTS / self.selected_name
        self.open_directory(selected if selected.is_dir() else WEIGHTS)

    def close(self) -> None:
        if not self.refresh():
            if not messagebox.askyesno('状态暂时无法读取', '只关闭控制台窗口？正在运行的训练进程会继续。', parent=self.window):
                return
            self.destroy()
            return
        if not self.is_busy:
            self.destroy()
            return
        if not self.controlled:
            if messagebox.askyesno('已有训练正在运行', '此进程不由手动入口控制。只关闭窗口，训练继续运行？', parent=self.window):
                self.destroy()
            return
        answer = messagebox.askyesnocancel('训练仍在运行',
                    '是否保存并暂停后关闭？\n\n是：保存并暂停，然后关闭。\n否：只关闭窗口，训练继续运行。\n取消：返回控制台。', parent=self.window)
        if answer is True:
            self.close_after_pause = True
            self.request_pause()
        elif answer is False:
            self.destroy()

    def destroy(self) -> None:
        for timer in (self.pending_timer, self.regular_timer):
            if timer:
                self.window.after_cancel(timer)
        self.pending_timer = self.regular_timer = None
        self.window.destroy()

    def interface_report(self) -> dict:
        return {'标题': self.window.title(), '选择实验': self.selector.get(),
                '状态': self.status.get(), '开始按钮可用': str(self.start_button['state']) != 'disabled',
                '暂停按钮可用': str(self.pause_button['state']) != 'disabled',
                '实验选择可用': str(self.selector['state']) != 'disabled',
                '自动刷新毫秒': REFRESH_MS, '待确认刷新毫秒': PENDING_MS,
                '启动时自动训练': False, '定时开始': False, '定时暂停': False,
                '阶段计划文件': str(STAGE_PLAN), '当前阶段目标': self.stage_goal,
                '阶段计划错误': text_value(self.stage_error, ''),
                '详情': self.details.get('1.0', 'end').strip(),
                '实际解释器': sys.executable, '读取错误': text_value(self.read_error, '')}


def selftest() -> dict:
    checks = []
    assert PYTHON.is_file() and RUNNER.is_file()
    for _, name in EXPERIMENTS:
        cfg = shared_json(config_path(name))
        assert cfg['实验编号'] == name and int(cfg['总训练步数']) > 0
        checks.append({'检查': name + ' 配置可读、编号匹配', '结果': 'PASS'})
    with tempfile.TemporaryDirectory(prefix='控制台自检_') as directory:
        path = Path(directory) / '模拟控制.json'
        atomic_json(path, {'中文': '旧值', '步数': 0})
        assert shared_json(path) == {'中文': '旧值', '步数': 0}
        atomic_json(path, {'中文': '替换后', '步数': 2551})
        assert shared_json(path) == {'中文': '替换后', '步数': 2551}
        checks.append({'检查': '共享读取和中文 JSON 原子替换', '结果': 'PASS'})
        request = pause_value({'控制令牌': '自检令牌', '进程PID': os.getpid(), '实验编号': '独立自检'})
        atomic_json(path, request)
        assert shared_json(path) == request and pid_alive(os.getpid())
        assert not TrainingWindow.matching(request, {**request, '控制令牌': '错误令牌'})
        assert not TrainingWindow.matching(request, {**request, '进程PID': request['进程PID'] + 1})
        assert not TrainingWindow.matching(request, {**request, '实验编号': '错误实验'})
        checks.append({'检查': '暂停请求包含令牌、PID、实验编号；错误身份不匹配', '结果': 'PASS'})
        checkpoint = Path(directory) / '独立模拟断点.pth'
        checkpoint.write_text('仅用于控制台完成条件的模拟文件，不是模型', encoding='utf-8')
        completed = {'状态': '暂停已保存', '进程PID': 2_000_000_001,
                     '实际训练步数': 6, '最后断点步数': 6, '断点': str(checkpoint)}
        assert saved_and_exited(completed)
        for changes in ({'进程PID': os.getpid()}, {'进程PID': None},
                        {'实际训练步数': None}, {'最后断点步数': 5},
                        {'断点': str(checkpoint) + '.不存在'}, {'状态': '运行中'}):
            assert not saved_and_exited({**completed, **changes})
        checks.append({'检查': '安全完成需要进程退出、实际步数等于断点步数且断点存在', '结果': 'PASS'})
    arguments = launch_arguments(EXPERIMENTS[0][1], '自检令牌', '独立自检')
    assert '--截止时间' not in arguments and '--本段步数' not in arguments
    assert arguments[0] == str(PYTHON) and arguments[2] == str(RUNNER)
    checks.append({'检查': '明文 Python 参数、无时间截止、无固定分段步数', '结果': 'PASS'})
    report = {'状态': 'PASS', '未启动训练': True, '测试时间': dt.datetime.now().isoformat(timespec='seconds'),
              '界面文件': str(Path(__file__).absolute()), 'Tk版本': tk.TkVersion,
              '普通刷新秒': REFRESH_MS // 1000, '检查': checks,
              '当前控制状态': {k: v for k, v in (shared_json(CONTROLLER) or {}).items()
                            if k not in ('控制令牌', '实际参数列表')}}
    atomic_json(TEST_OUTPUT / '普通Python控制台自检结果.json', report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--自检', action='store_true', help='检查读取、写入与参数，不训练')
    group.add_argument('--界面自检', action='store_true', help='创建界面并检查按钮状态，不训练')
    group.add_argument('--预览', action='store_true', help='保存实际窗口预览后退出，不训练')
    args = parser.parse_args()
    if args.自检:
        print(json.dumps(selftest(), ensure_ascii=False, indent=2))
        return
    if os.name == 'nt':
        # 使用系统标准 DPI API，让窗口与预览按真实屏幕像素定位。
        try:
            ctypes.WinDLL('shcore').SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    mutex = WindowMutex()
    window = None
    try:
        if not (args.界面自检 or args.预览) and not mutex.acquire():
            print('训练控制台已经打开，请切换到已有窗口。')
            window = tk.Tk()
            window.withdraw()
            messagebox.showinfo('图像复原实验', '训练控制台已经打开，请切换到已有窗口。', parent=window)
            return
        window = tk.Tk()
        if args.界面自检:
            window.withdraw()
        app = TrainingWindow(window)
        window.update_idletasks()
        if args.界面自检 or args.预览:
            report = app.interface_report()
            atomic_json(TEST_OUTPUT / '普通Python界面自检结果.json', report)
            if args.预览:
                from PIL import ImageGrab
                window.update()
                # 等窗口绘制完成后截图；常规界面不会执行此自检等待。
                window.after(450, window.quit)
                window.mainloop()
                path = TEST_OUTPUT / '普通Python控制台界面.png'
                if os.name == 'nt':
                    user = ctypes.WinDLL('user32', use_last_error=True)
                    user.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                    user.GetAncestor.restype = ctypes.c_void_p
                    hwnd = user.GetAncestor(window.winfo_id(), 2)
                    ImageGrab.grab(window=hwnd).save(path)
                else:
                    bounds = (window.winfo_rootx(), window.winfo_rooty(),
                              window.winfo_rootx() + window.winfo_width(),
                              window.winfo_rooty() + window.winfo_height())
                    ImageGrab.grab(bbox=bounds).save(path)
                report['预览图片'] = str(path)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return
        print('中文训练控制台已打开。由你点击开始/继续训练；关闭本启动窗口不会自动开始训练。', flush=True)
        print('普通刷新间隔为 2 分钟。训练进程使用独立可见窗口；详细输出保存在运行日志目录。', flush=True)
        app.begin_timer()
        window.mainloop()
    finally:
        if window is not None:
            try:
                if window.winfo_exists():
                    window.destroy()
            except tk.TclError:
                pass
        mutex.release()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
