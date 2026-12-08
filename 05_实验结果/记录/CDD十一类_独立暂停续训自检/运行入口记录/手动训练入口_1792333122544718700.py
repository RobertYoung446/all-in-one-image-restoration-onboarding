"""手动开始/安全暂停正式训练；不设置时钟截止，不修改训练身份或学习逻辑。"""
import argparse
import contextlib
import ctypes
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal as real_signal
import sys
import threading
import time
import traceback

from 安全续训入口 import atomic_json, atomic_checkpoint, sha256


ROOT = Path(__file__).resolve().parent.parent


def read_shared_json(path):
    """允许 Windows 写入者原子替换正在读取的进度文件。"""
    path = Path(path)
    if os.name != 'nt':
        return json.loads(path.read_text(encoding='utf-8-sig'))
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_void_p]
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
    with os.fdopen(fd, 'r', encoding='utf-8-sig') as f:
        return json.load(f)


class LocalSignalProxy:
    """只替换 trainer.signal；保留真实信号处理并捕获其安全停止回调。"""
    def __init__(self):
        self.SIGINT = real_signal.SIGINT
        self.SIGTERM = real_signal.SIGTERM
        self._lock = threading.Lock()
        self._callbacks = {}
        self._originals = {}
        self._pause = False

    def signal(self, signum, callback):
        previous = real_signal.signal(signum, callback)
        with self._lock:
            self._originals.setdefault(signum, previous)
            self._callbacks[signum] = callback
            pending = self._pause
        if pending:
            callback(signum, None)
        return previous

    def request_pause(self):
        with self._lock:
            self._pause = True
            callback = self._callbacks.get(self.SIGTERM) or self._callbacks.get(self.SIGINT)
        if callback is not None:
            callback(self.SIGTERM, None)

    def restore(self):
        for signum, previous in self._originals.items():
            real_signal.signal(signum, previous)


def pid_alive(pid):
    if int(pid) <= 0:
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


class ControlDirectoryLock:
    """控制窗口最多接管一个训练进程，防止不同组并行占用并覆盖控制状态。"""
    def __init__(self, directory, token):
        self.path = Path(directory).resolve() / '手动控制独占锁.json'
        self.token = token
        self.owned = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            except FileExistsError:
                previous = read_shared_json(self.path)
                if pid_alive(previous.get('进程PID', 0)):
                    raise RuntimeError(f'控制目录已有活动训练，拒绝重复启动：{previous}')
                self.path.unlink()
                continue
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump({'进程PID': os.getpid(), '控制令牌': self.token,
                           '创建Unix时间': time.time()}, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            self.owned = True
            return self
        raise RuntimeError('无法取得手动控制目录的独占锁')

    def __exit__(self, exc_type, exc, tb):
        if self.owned:
            self.path.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--配置', required=True)
    parser.add_argument('--控制令牌', required=True)
    parser.add_argument('--控制目录', required=True)
    parser.add_argument('--实验段名', default=None)
    parser.add_argument('--本段步数', type=int, default=None,
                        help='仅用于独立自检；交互窗口不传此参数')
    # 不接受 --截止时间；只有手动请求和配置总步数能结束正式运行。
    args = parser.parse_args()
    if not args.控制令牌 or len(args.控制令牌) > 128:
        parser.error('控制令牌必须为非空字符串，最长 128 个字符')
    if args.本段步数 is not None and args.本段步数 < 0:
        parser.error('本段步数不能小于零')
    return args


def run(args):
    cfg_path = Path(args.配置).resolve()
    cfg = read_shared_json(cfg_path)
    exp = str(cfg['实验编号'])
    segment = args.实验段名 or f'手动训练_{time.strftime("%Y%m%d_%H%M%S")}'
    for label, value in [('实验编号', exp), ('实验段名', segment)]:
        if not value or any(c in value for c in '/\\:') or value in ('.', '..'):
            raise ValueError(f'{label}只能是目录名')
    control_dir = Path(args.控制目录).resolve()
    control_dir.mkdir(parents=True, exist_ok=True)
    control_file = control_dir / '手动控制状态.json'
    pause_file = control_dir / '暂停请求.json'
    trainer_status_file = ROOT / '05_实验结果/记录' / exp / '运行状态.json'
    logs = ROOT / '运行日志/手动训练'
    logs.mkdir(parents=True, exist_ok=True)
    safe_token = hashlib.sha256(args.控制令牌.encode()).hexdigest()[:8]
    log_path = logs / f'{segment}_{safe_token}.log'
    status_lock = threading.RLock()
    started = time.time()
    status = {
        '状态': '启动中', '控制令牌': args.控制令牌, '进程PID': os.getpid(),
        '实验编号': exp, '配置文件': str(cfg_path), '实验段名': segment,
        '控制目录': str(control_dir), '运行状态文件': str(trainer_status_file),
        '开始Unix时间': started, '更新Unix时间': started,
        '实际训练步数': None, '断点': None, '暂停请求Unix时间': None,
        '入口SHA256': sha256(__file__),
        '安全保存入口SHA256': sha256(ROOT / '运行脚本/安全续训入口.py'),
        '日志文件': str(log_path), '本段截止Unix时间': None,
        '控制说明': '只按用户暂停请求安全保存退出；配置总训练步数达到时自然结束',
        '实际解释器': sys.executable, '实际参数列表': list(sys.argv),
    }

    def write_status(changes=None):
        with status_lock:
            if changes:
                status.update(changes)
            status['更新Unix时间'] = time.time()
            atomic_json(control_file, status)

    def trainer_progress():
        try:
            record = read_shared_json(trainer_status_file)
        except (OSError, ValueError):
            return None
        if record.get('进程PID') == os.getpid() and record.get('实验编号') == exp:
            return record
        return None

    stopped = threading.Event()
    proxy = LocalSignalProxy()
    pause_seen = threading.Event()

    def watcher():
        last_error = None
        while not stopped.is_set():
            try:
                if not pause_seen.is_set():
                    try:
                        request = read_shared_json(pause_file)
                    except (OSError, ValueError):
                        request = None
                    if (isinstance(request, dict)
                            and request.get('控制令牌') == args.控制令牌
                            and request.get('进程PID') == os.getpid()
                            and request.get('实验编号') == exp):
                        pause_seen.set()
                        proxy.request_pause()
                        write_status({'状态': '暂停请求已接收',
                                      '暂停请求Unix时间': time.time()})
                        print('已接收手动暂停请求；当前步骤或验证结束后保存完整断点。', flush=True)
                record = trainer_progress()
                changes = {}
                if record:
                    changes = {
                        '实际训练步数': record.get('实际训练步数'),
                        '总训练步数': record.get('总训练步数'),
                        '断点': record.get('最后断点'),
                        '最后断点步数': record.get('最后断点步数'),
                        '平均每步秒': record.get('平均每步秒'),
                        '正式训练状态': record.get('状态'),
                        '最后验证步数': record.get('最后验证步数'),
                    }
                    if not pause_seen.is_set():
                        changes['状态'] = '运行中'
                write_status(changes)
                last_error = None
            except Exception as exc:
                message = f'{type(exc).__name__}: {exc}'
                if message != last_error:
                    print(f'手动控制进度写入暂时失败：{message}', file=sys.stderr, flush=True)
                    last_error = message
            stopped.wait(0.5)

    thread = None
    trainer = None
    original_signal = None
    sleep_guard = None
    old_argv = list(sys.argv)
    failure = None
    with log_path.open('a', encoding='utf-8', buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            write_status()
            print(f'手动训练启动：{exp}，PID={os.getpid()}，段名={segment}。无时钟截止。', flush=True)
            if os.name == 'nt':
                sleep_guard = ctypes.WinDLL('kernel32', use_last_error=True).SetThreadExecutionState
                sleep_guard.argtypes = [ctypes.c_uint32]
                sleep_guard.restype = ctypes.c_uint32
                if not sleep_guard(0x80000001):
                    print('Windows 睡眠防护未成功，错误码：' + str(ctypes.get_last_error()), flush=True)
            thread = threading.Thread(target=watcher, name='手动暂停请求监视', daemon=True)
            thread.start()
            trainer = importlib.import_module('正式分段训练')
            original_signal = trainer.signal
            trainer.signal = proxy
            trainer.atomic_json = atomic_json
            trainer.atomic_checkpoint = atomic_checkpoint
            forwarded = [str(Path(trainer.__file__).resolve()), '--配置', str(cfg_path),
                         '--实验段名', segment]
            if args.本段步数 is not None:
                forwarded += ['--本段步数', str(args.本段步数)]
            snapshots = ROOT / '05_实验结果/记录' / exp / '运行入口记录'
            snapshots.mkdir(parents=True, exist_ok=True)
            stamp = time.time_ns()
            entry_snapshot = snapshots / f'手动训练入口_{stamp}.py'
            io_snapshot = snapshots / f'安全保存入口_{stamp}.py'
            entry_snapshot.write_bytes(Path(__file__).read_bytes())
            io_snapshot.write_bytes((ROOT / '运行脚本/安全续训入口.py').read_bytes())
            atomic_json(snapshots / f'手动训练入口_{stamp}.json', {
                **status, '类型': '原正式训练学习逻辑 + 有限重试 I/O + 手动安全停止入口',
                '入口文件': str(Path(__file__).resolve()), '入口快照': str(entry_snapshot),
                '安全保存入口快照': str(io_snapshot),
                '正式训练脚本SHA256': sha256(trainer.__file__),
                '配置SHA256': sha256(cfg_path), '正式模块参数列表': forwarded,
                '替换属性': ['trainer.atomic_json', 'trainer.atomic_checkpoint', 'trainer.signal'],
                '停止方式': '仅调用原正式模块已注册的 signal_stop 闭包，不发硬终止信号',
                '身份说明': '模型、优化器、RNG、采样、验证与正式断点身份校验沿用原正式模块。'
            })
            sys.argv = forwarded
            trainer.main()
        except BaseException as exc:
            failure = exc
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        finally:
            stopped.set()
            if thread is not None:
                thread.join(timeout=10)
            sys.argv = old_argv
            if trainer is not None and original_signal is not None:
                trainer.signal = original_signal
            proxy.restore()
            if sleep_guard is not None:
                sleep_guard(0x80000000)
            record = trainer_progress()
            changes = {'结束Unix时间': time.time()}
            if record:
                changes.update({
                    '实际训练步数': record.get('实际训练步数'),
                    '总训练步数': record.get('总训练步数'),
                    '断点': record.get('最后断点'),
                    '最后断点步数': record.get('最后断点步数'),
                    '正式训练状态': record.get('状态'),
                    '结束原因': record.get('结束原因'),
                })
            if failure:
                changes.update({'状态': '失败', '错误': f'{type(failure).__name__}: {failure}'})
            elif record and record.get('状态') == '预算训练结束':
                changes['状态'] = '预算训练结束'
            elif (record and record.get('状态') == '分段暂停'
                  and record.get('最后断点步数') == record.get('实际训练步数')
                  and Path(record.get('最后断点') or '').is_file()):
                changes['状态'] = '暂停已保存'
            else:
                changes.update({'状态': '失败', '错误': '未找到此进程完整保存并暂停的正式训练状态'})
                failure = RuntimeError(changes['错误'])
            write_status(changes)
            print(f'手动训练结束：{changes["状态"]}，步数={changes.get("实际训练步数")}。', flush=True)
    if failure:
        raise failure


if __name__ == '__main__':
    parsed = parse_args()
    with ControlDirectoryLock(parsed.控制目录, parsed.控制令牌):
        run(parsed)
