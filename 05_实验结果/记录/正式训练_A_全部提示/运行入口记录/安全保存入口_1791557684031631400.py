"""加载未修改的正式训练脚本，仅为 Windows 原子替换添加有限重试。

默认参数完全透传给正式分段训练.main；--自检 只测试文件保存，不训练。
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent.parent
RETRY_DELAYS = (0.05, 0.10, 0.20, 0.40, 0.80, 1.00, 1.00, 1.00)
TRANSIENT_WINERRORS = (5, 32, 33)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def replace_with_retry(temp, path, *, replace=None, sleep=None):
    """最多 9 次替换，累计最多等待 4.55 秒；其余异常原样传播。"""
    replace = os.replace if replace is None else replace
    sleep = time.sleep if sleep is None else sleep
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            replace(temp, path)
            if attempt:
                print(f'原子替换重试成功：{path}，重试 {attempt} 次', file=sys.stderr, flush=True)
            return
        except PermissionError as exc:
            if getattr(exc, 'winerror', None) not in TRANSIENT_WINERRORS or attempt == len(RETRY_DELAYS):
                raise
            if not attempt:
                print(f'原子替换遇到临时 Windows 占用，开始有限重试：{path}；{exc}',
                      file=sys.stderr, flush=True)
            sleep(RETRY_DELAYS[attempt])


def atomic_json(path, obj):
    # 与正式脚本的写入步骤相同；唯一变化是 replace 的有限重试。
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    replace_with_retry(temp, path)


def atomic_checkpoint(path, obj):
    import torch
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    try:
        with temp.open('wb') as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def permission_error(winerror):
    exc = PermissionError(13, '模拟 Windows 原子替换暂时占用')
    exc.winerror = winerror
    return exc


def selftest():
    checks = []
    original_replace = os.replace
    original_sleep = time.sleep
    with tempfile.TemporaryDirectory(prefix='安全保存自检_') as directory:
        dest = Path(directory) / '进度.json'
        dest.write_text('{"旧记录": true}', encoding='utf-8')
        calls = []
        sleeps = []
        def transient(source, target):
            calls.append((source, target))
            if len(calls) <= 2:
                raise permission_error(5 if len(calls) == 1 else 32)
            original_replace(source, target)
        try:
            os.replace = transient
            time.sleep = sleeps.append
            atomic_json(dest, {'记录': '新记录', '步数': 471})
            assert json.loads(dest.read_text(encoding='utf-8')) == {'记录': '新记录', '步数': 471}
            assert len(calls) == 3 and sleeps == list(RETRY_DELAYS[:2])
            checks.append({'检查': 'atomic_json 两次临时占用后成功，实际读取新 JSON', '结果': 'PASS'})

            calls.clear()
            sleeps.clear()
            failure = permission_error(33)
            def persistent(source, target):
                calls.append((source, target))
                raise failure
            os.replace = persistent
            try:
                atomic_json(dest, {'不应替换': True})
                raise AssertionError('超限错误被吞掉')
            except PermissionError as exc:
                assert exc is failure
            assert len(calls) == 9 and sleeps == list(RETRY_DELAYS)
            assert json.loads(dest.read_text(encoding='utf-8')) == {'记录': '新记录', '步数': 471}
            checks.append({'检查': '超限后原异常传播，原目标仍完整', '结果': 'PASS',
                           '尝试次数': len(calls), '最大等待秒': sum(sleeps)})

            for failure in [PermissionError(13, '没有已识别 Windows 错误码'),
                            permission_error(87), OSError(28, '模拟磁盘满')]:
                calls.clear()
                sleeps.clear()
                def unrelated(source, target, error=failure):
                    calls.append((source, target))
                    raise error
                os.replace = unrelated
                try:
                    atomic_json(dest, {'不应替换': True})
                    raise AssertionError('不相关错误被吞掉')
                except OSError as exc:
                    assert exc is failure
                assert len(calls) == 1 and not sleeps
            checks.append({'检查': '非指定 PermissionError / 其他真实 OSError 不重试、不吞掉', '结果': 'PASS'})
        finally:
            os.replace = original_replace
            time.sleep = original_sleep

    report = {'状态': 'PASS', '检查': checks, '入口SHA256': sha256(__file__),
              '正式训练脚本SHA256': sha256(ROOT / '运行脚本/正式分段训练.py'),
              '测试Unix时间': time.time(), '未启动训练': True}
    target = ROOT / '05_实验结果/记录/安全续训入口自检结果.json'
    atomic_json(target, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def record_patch(trainer):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--配置', required=True)
    args, _ = parser.parse_known_args()
    config_path = Path(args.配置).resolve()
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    experiment = str(config['实验编号'])
    if not experiment or any(c in experiment for c in '/\\:') or experiment in ('.', '..'):
        raise ValueError('实验编号只能是目录名')
    out = ROOT / '05_实验结果/记录' / experiment / '运行入口记录'
    stamp = time.time_ns()
    snapshot = out / f'安全续训入口_{stamp}.py'
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(Path(__file__).read_bytes())
    atomic_json(out / f'安全续训入口_{stamp}.json', {
        '类型': 'Windows 保存 I/O 修复入口，学习逻辑未更改',
        '入口文件': str(Path(__file__).resolve()), '入口SHA256': sha256(__file__),
        '入口快照': str(snapshot), '正式训练文件': str(Path(trainer.__file__).resolve()),
        '正式训练脚本SHA256': sha256(trainer.__file__),
        '配置文件': str(config_path), '配置SHA256': sha256(config_path),
        '实际解释器': sys.executable, '实际参数列表': sys.argv,
        '进程PID': os.getpid(), '开始Unix时间': time.time(),
        '替换函数': ['atomic_json', 'atomic_checkpoint'],
        '允许重试异常': '仅 PermissionError 且 winerror 为 5 / 32 / 33',
        '最大替换尝试次数': len(RETRY_DELAYS) + 1,
        '重试等待秒': list(RETRY_DELAYS), '累计最大等待秒': sum(RETRY_DELAYS),
        '身份说明': '断点身份继续严格校验原正式脚本、公共工具、官方模型、配置与清单。'
                    '新增入口及其 I/O 补丁另行留痕，不将入口冒称为原源码。'
    })


def main():
    if sys.argv[1:] == ['--自检']:
        selftest()
        return
    trainer = importlib.import_module('正式分段训练')
    record_patch(trainer)
    trainer.atomic_json = atomic_json
    trainer.atomic_checkpoint = atomic_checkpoint
    trainer.main()


if __name__ == '__main__':
    main()
