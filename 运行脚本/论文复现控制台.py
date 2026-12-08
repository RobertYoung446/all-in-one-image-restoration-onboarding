"""论文指标评价的中文进度窗口；两分钟自动刷新，支持安全暂停和续跑。"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from 文件共享读取 import read_text_shared

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path('E:/图像复原实验资源/论文指标复现/2026年10月12日_官方协议完整评价')


def launch_settings(output):
    """使用首次实验的真实解释器和参数，不能用GUI所在目录推断。"""
    identity_file = output / '实验身份.json'
    identity = json.loads(identity_file.read_text(encoding='utf-8-sig')) if identity_file.exists() else {}
    interpreter = identity.get('运行环境身份', {}).get('解释器', str(Path(sys.executable).resolve()))
    if not Path(interpreter).is_file():
        raise FileNotFoundError(f'原实验解释器不存在：{interpreter}')
    command = [interpreter, '-u', str(ROOT / '运行脚本/论文协议完整评价.py'),
               '--结果目录', str(output), '--线程', str(identity.get('线程', 8)),
               '--数量', str(identity.get('数量限制', 0)),
               '--完成后脚本', str(ROOT / '运行脚本/生成论文复现汇报.py')]
    if identity:
        command.append('--继续')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    weight = identity.get('权重', {}).get('路径')
    if weight:
        env['IR_RESOURCE_ROOT'] = str(Path(weight).parent.parent)
    return command, env


def alive(pid):
    if not pid:
        return False
    dll = ctypes.WinDLL('kernel32', use_last_error=True)
    dll.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
    dll.OpenProcess.restype = ctypes.c_void_p
    dll.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    dll.GetExitCodeProcess.restype = ctypes.c_bool
    dll.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = dll.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return ctypes.get_last_error() == 5
    try:
        code = ctypes.c_ulong()
        return bool(dll.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally:
        dll.CloseHandle(handle)


class Console:
    def __init__(self, window, output, *, launcher=None,
                 title='论文 PSNR / SSIM 复现进度 · 可暂停续跑',
                 heading='论文指标完整评价',
                 model_note='本轮使用官方预训练权重，不是A组两万步自训练权重。'):
        self.window, self.output = window, output
        self.launcher = launcher or launch_settings
        self.model_note = model_note
        self.timer = None
        self.child = None
        self.pending_resume = False
        self.phase = ''
        self.last_error = ''
        self.log_offset = 0
        self.last_signature = None
        window.title(title)
        window.geometry('850x600')
        window.minsize(720, 500)
        frame = ttk.Frame(window, padding=18)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text=heading, font=('Microsoft YaHei UI', 19, 'bold')).pack(anchor='w')
        ttk.Label(frame, text='每2分钟自动刷新；暂停会等当前图像保存完成。关闭此窗口不会停止评价。').pack(anchor='w', pady=(8, 12))
        self.label = tk.StringVar(value='正在读取进度…')
        ttk.Label(frame, textvariable=self.label, font=('Microsoft YaHei UI', 12)).pack(anchor='w')
        self.progress = ttk.Progressbar(frame, maximum=804)
        self.progress.pack(fill='x', pady=12)
        buttons = ttk.Frame(frame)
        buttons.pack(fill='x', pady=(0, 12))
        ttk.Button(buttons, text='立即刷新', command=self.refresh).pack(side='left', padx=(0, 8))
        self.pause_button = ttk.Button(buttons, text='暂停评价', command=self.pause)
        self.pause_button.pack(side='left', padx=(0, 8))
        self.resume_button = ttk.Button(buttons, text='开始 / 继续评价', command=self.resume)
        self.resume_button.pack(side='left', padx=(0, 8))
        ttk.Button(buttons, text='打开结果目录', command=lambda: os.startfile(str(self.output))).pack(side='left')
        self.text = tk.Text(frame, wrap='word', font=('Microsoft YaHei UI', 10), height=19)
        self.text.pack(fill='both', expand=True)
        self.refresh()
        window.after(500, self.poll_control)

    def read(self, name):
        path = self.output / name
        return json.loads(read_text_shared(path)) if path.exists() else {}

    def running(self):
        if self.child is not None and self.child.poll() is None:
            return True
        lock = self.read('运行锁.json')
        return alive(lock.get('PID'))

    def refresh(self):
        if self.timer:
            self.window.after_cancel(self.timer)
        try:
            state = self.read('实时状态.json')
            done, total = state.get('已完成', 0), state.get('目标', 804)
            running = self.running()
            status = state.get('状态', '正在准备数据' if running else '尚未开始')
            if not running and status in ('正在推理', '正在加载模型', '准备推理'):
                status = '进程已退出，已保存结果保留，可继续'
            if self.phase:
                status = self.phase
            self.label.set(f'{status}    {done} / {total}    自动刷新间隔：2分钟')
            self.progress.configure(maximum=total, value=done)
            remain = state.get('预计剩余秒')
            remaining = f'{remain/3600:.2f} 小时（按当前平均速度估计）' if remain is not None else '首张完成后估计'
            pause = (self.output / '请求暂停.txt').exists()
            complete = state.get('状态') == '完整评价已完成'
            self.pause_button.configure(state='normal' if running and not pause else 'disabled')
            self.resume_button.configure(state='disabled' if complete or self.pending_resume or (running and not pause) else 'normal')
            report = self.read('汇报生成状态.json')
            lines = [f'结果目录：{self.output}', '', f'进程PID：{state.get("PID", "准备中")}',
                     f'评价进程运行：{"是" if running else "否"}',
                     f'最后更新时间：{state.get("最后更新时间", "准备中")}',
                     f'当前设置：{state.get("当前组别", "")}',
                     f'当前图像：{state.get("当前样本", "")}', f'预计剩余：{remaining}',
                     f'暂停请求：{"已发送，等待图像保存边界" if pause and running else "已暂停" if pause else "无"}',
                     f'汇报材料：{report.get("状态", "全部评价完成后自动生成")}', '',
                     '每张保存：退化输入.png、清晰目标.png、模型复原.png、复原_float32.npy、完成记录.json。',
                     '汇总指标.csv 和论文对照.csv 会随已完成样本更新；正式报告完成后生成。',
                     self.model_note]
            latest = state.get('最近指标')
            if latest:
                lines += ['', f'最近一张 PSNR：{latest["复原PSNR"]:.4f} dB；SSIM：{latest["复原SSIM"]:.6f}']
            if state.get('错误'):
                lines += ['', '错误信息：', state['错误']]
            if self.last_error:
                lines += ['', '本次启动失败原因：', self.last_error]
            if self.pending_resume:
                lines += ['', '已安排自动继续：当前图像保存、原评价进程退出后，自动从下一张继续。']
            self.text.configure(state='normal')
            self.text.delete('1.0', 'end')
            self.text.insert('end', '\n'.join(lines))
            self.text.configure(state='disabled')
        except Exception as exc:
            self.label.set(f'读取进度暂时失败：{exc}')
        self.timer = self.window.after(120000, self.refresh)

    def poll_control(self):
        """仅控制状态短轮询；正常指标仍每120秒刷新。"""
        try:
            if self.child is not None:
                code = self.child.poll()
                if code is not None:
                    self.child = None
                    if code:
                        self.pending_resume = False
                        self.phase = f'启动或评价失败（退出码{code}），请查看下方原因'
                        log = self.output / '运行输出.log'
                        with log.open('rb') as stream:
                            stream.seek(self.log_offset)
                            self.last_error = stream.read()[-10000:].decode('utf-8', errors='replace').strip()
                        if not self.last_error:
                            self.last_error = '子进程未输出错误详情，请查看运行输出.log。'
                    else:
                        self.phase = ''
            running = self.running()
            state = self.read('实时状态.json')
            if self.pending_resume and not running:
                self.pending_resume = False
                if state.get('状态') != '完整评价已完成':
                    self.start_process()
                    running = self.running()
            if running and not (self.output / '请求暂停.txt').exists() and state.get('状态') in ('正在推理', '正在加载模型', '准备推理'):
                self.phase = ''
            signature = (running, state.get('状态'), (self.output / '请求暂停.txt').exists(),
                         self.pending_resume, self.phase, self.last_error)
            if signature != self.last_signature:
                self.last_signature = signature
                self.refresh()
        except Exception as exc:
            self.phase = f'控制状态读取失败：{exc}'
            self.refresh()
        self.window.after(750, self.poll_control)

    def pause(self):
        try:
            if not self.running():
                messagebox.showinfo('评价进度', '当前没有运行中的评价进程。已完成数据会继续保留。')
                return
            (self.output / '请求暂停.txt').write_text('用户通过中文窗口请求在图像保存完成后暂停。\n', encoding='utf-8')
            self.pending_resume = False
            self.phase = '正在暂停：等待当前图像保存完成'
            self.refresh()
        except Exception as exc:
            messagebox.showerror('暂停失败', str(exc))

    def resume(self):
        try:
            if self.running():
                if (self.output / '请求暂停.txt').exists() or self.read('实时状态.json').get('状态') == '已暂停':
                    self.pending_resume = True
                    self.phase = '正在等待暂停完成，随后自动继续'
                    self.refresh()
                return
            state = self.read('实时状态.json')
            if state.get('状态') == '完整评价已完成':
                messagebox.showinfo('评价完成', '804次评价已经完成，请查看结果目录中的汇报说明。')
                return
            self.start_process()
        except Exception as exc:
            self.phase = '开始或继续失败'
            self.last_error = str(exc)
            self.refresh()
            messagebox.showerror('开始或继续失败', str(exc))

    def start_process(self):
        self.output.mkdir(parents=True, exist_ok=True)
        command, env = self.launcher(self.output)
        (self.output / '请求暂停.txt').unlink(missing_ok=True)
        log_path = self.output / '运行输出.log'
        self.log_offset = log_path.stat().st_size if log_path.exists() else 0
        self.last_error = ''
        self.phase = '正在启动：核对原有数据与已保存结果，请稍候'
        with log_path.open('ab') as log:
            # CREATE_NO_WINDOW使此电脑的platform版本报告改变，触发实验身份校验。
            # 保持与首次启动相同的控制台继承方式，不绕过或修改实验身份。
            self.child = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=log,
                                          stderr=subprocess.STDOUT, creationflags=0)
        self.refresh()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--结果目录', default=str(DEFAULT))
    parser.add_argument('--继续评价', action='store_true', help='打开后从保存点继续；普通双击不自动开始')
    args = parser.parse_args()
    window = tk.Tk()
    console = Console(window, Path(args.结果目录))
    if args.继续评价:
        window.after(500, console.resume)
    window.mainloop()


if __name__ == '__main__':
    main()
