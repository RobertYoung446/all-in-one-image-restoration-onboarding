"""仅在独立两图目录验证本机测试的图像边界暂停及严格续跑。"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('E:/图像复原实验资源/本机两万步模型测试/启动自检_两图暂停续跑')
EVALUATOR = ROOT / '运行脚本/本机两万步完整评价.py'
PYTHON = Path('E:/Anaconda3/envs/promptir310/python.exe')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--结果目录', default=str(OUTPUT))
    args = parser.parse_args()
    OUTPUT = Path(args.结果目录).resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / '实验身份.json').exists():
        raise RuntimeError('测试结果已存在，拒绝覆盖')
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    command = [str(PYTHON), '-u', str(EVALUATOR), '--结果目录', str(OUTPUT), '--数量', '2', '--线程', '8']
    with (OUTPUT / '暂停续跑验证日志.txt').open('wb') as log:
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=0)
        began = time.monotonic()
        requested = False
        while child.poll() is None:
            status_path = OUTPUT / '实时状态.json'
            if status_path.exists():
                state = read(status_path)
                if not requested and state.get('状态') == '正在加载模型':
                    (OUTPUT / '请求暂停.txt').write_text('加载首张模型后申请图像边界暂停', encoding='utf-8')
                    requested = True
            if time.monotonic() - began > 300:
                child.terminate()
                raise RuntimeError('首次测试超时，已停止本测试子进程')
            time.sleep(.1)
        if child.returncode != 0:
            raise RuntimeError(f'首次测试子进程失败：{child.returncode}；见验证日志')
        paused = read(OUTPUT / '实时状态.json')
        assert requested and paused['状态'] == '已暂停' and paused['已完成'] == 1, paused
        record_paths = list((OUTPUT / '逐图结果').rglob('完成记录.json'))
        assert len(record_paths) == 1
        first = read(record_paths[0])
        old_sha = {str(path): sha(path) for path in [record_paths[0], OUTPUT / '实验身份.json']}
        old_sha.update({str(OUTPUT / rel): sha(OUTPUT / rel) for rel in first['保存文件']})
        (OUTPUT / '请求暂停.txt').unlink()
        resumed = subprocess.Popen(command + ['--继续'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=0)
        began = time.monotonic()
        while resumed.poll() is None:
            if time.monotonic() - began > 300:
                resumed.terminate()
                raise RuntimeError('续跑测试超时，已停止本测试子进程')
            time.sleep(.2)
        if resumed.returncode != 0:
            raise RuntimeError(f'续跑测试子进程失败：{resumed.returncode}；见验证日志')
    final = read(OUTPUT / '实时状态.json')
    assert final['状态'] == '冒烟评价已完成' and final['已完成'] == 2, final
    assert all(sha(Path(path)) == before for path, before in old_sha.items())
    result = {'状态': 'PASS', '首次暂停完成数': paused['已完成'], '续跑最终完成数': final['已完成'],
              '图像边界暂停成功': True, '原已完成样本和实验身份SHA不变': True,
              '两次启动方式': '相同解释器、creationflags=0、UTF-8 stdout文件',
              '实验身份SHA256': final['实验身份SHA256'], '结果目录': str(OUTPUT)}
    (OUTPUT / '暂停续跑验证报告.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
