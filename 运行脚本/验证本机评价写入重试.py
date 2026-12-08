"""独立故障注入：验证Windows临时权限锁的有限重试及原文件保留。"""
import importlib.util
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('evaluation_retry_tested', ROOT / '运行脚本/本机两万步完整评价.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
OUTPUT = Path('E:/图像复原实验资源/本机两万步模型测试/启动自检_文件锁重试')


def permission(code):
    error = PermissionError(13, '故障注入：短暂Windows共享锁')
    error.winerror = code
    return error


def main():
    checks = []
    original_replace = module.os.replace
    with tempfile.TemporaryDirectory(prefix='评价写入重试_') as directory:
        target = Path(directory) / '实时状态.json'
        for code in (5, 32, 33):
            target.write_bytes(b'old')
            calls = []
            def transient(src, dst):
                calls.append(1)
                if len(calls) <= 2:
                    assert target.read_bytes() == b'old'
                    raise permission(code)
                return original_replace(src, dst)
            with patch.object(module.os, 'replace', side_effect=transient), patch.object(module.time, 'sleep') as sleep:
                module.atomic_bytes_retry(target, b'new')
                assert len(calls) == 3 and sleep.call_count == 2
            assert target.read_bytes() == b'new'
            checks.append({'故障': f'PermissionError WinError{code}两次后成功', '结果': 'PASS'})
        for error in (ValueError('非I/O错误'), OSError(28, '磁盘空间不足'), permission(999), PermissionError(13, '无Windows错误码')):
            target.write_bytes(b'old')
            with patch.object(module.os, 'replace', side_effect=error) as replace, patch.object(module.time, 'sleep') as sleep:
                try:
                    module.atomic_bytes_retry(target, b'new')
                    raise AssertionError('不应吞掉其他错误')
                except type(error) as caught:
                    assert caught is error
                assert replace.call_count == 1 and sleep.call_count == 0
            assert target.read_bytes() == b'old'
            checks.append({'故障': f'{type(error).__name__}:{error}', '立即传出且保留原文件': True, '结果': 'PASS'})
        target.write_bytes(b'old')
        error = permission(5)
        with patch.object(module.os, 'replace', side_effect=error) as replace, patch.object(module.time, 'sleep') as sleep:
            try:
                module.atomic_bytes_retry(target, b'new')
                raise AssertionError('耗尽后必须抛出')
            except PermissionError as caught:
                assert caught is error
            assert replace.call_count == len(module.ATOMIC_RETRY_DELAYS) + 1
            assert sleep.call_count == len(module.ATOMIC_RETRY_DELAYS)
            delay = sum(item.args[0] for item in sleep.call_args_list)
            assert delay < 10
        assert target.read_bytes() == b'old'
        assert not list(Path(directory).glob('*.临时'))
        checks.append({'故障': '持续PermissionError WinError5', '有限尝试次数': replace.call_count,
                       '总退避秒': delay, '耗尽后传出且保留原文件': True, '结果': 'PASS'})
    report = {'状态': 'PASS', '检查': checks, '实际等待说明': '故障注入将sleep替换为记录器，精确核验等待序列与上限',
              '评价包装器SHA256': module.core.sha_file(ROOT / '运行脚本/本机两万步完整评价.py'),
              '原官方核心SHA256': module.core.sha_file(ROOT / '运行脚本/论文协议完整评价.py')}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / '写入重试故障注入报告.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
