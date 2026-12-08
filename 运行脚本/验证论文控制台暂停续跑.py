"""独立四图真实推理集成测试，不改正式实验、评价脚本、身份及已有数据。"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path('E:/图像复原实验资源/论文指标复现/控制台暂停续跑自检_20261012')
FORMAL = Path('E:/图像复原实验资源/论文指标复现/2026年10月12日_官方协议完整评价')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    if OUTPUT.exists():
        raise RuntimeError('自检目录已存在，拒绝覆盖；请人工检查后另建新目录。')
    OUTPUT.mkdir(parents=True)
    report = {'开始时间': time.strftime('%Y-%m-%d %H:%M:%S %z'), '目标': 4,
              '输出目录': str(OUTPUT), '正式实验目录': str(FORMAL), '步骤': []}
    protected = [ROOT / '运行脚本/论文协议完整评价.py', FORMAL / '实验身份.json',
                 FORMAL / '冻结测试清单.json']
    before = {str(path): sha(path) for path in protected}
    controller_path = ROOT / '运行脚本/论文复现控制台.py'
    spec = importlib.util.spec_from_file_location('console_integration_test', controller_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    messages = []
    module.messagebox.showinfo = lambda title, text: messages.append({'类型': '提示', '标题': title, '内容': text})
    module.messagebox.showerror = lambda title, text: messages.append({'类型': '错误', '标题': title, '内容': text})
    window = module.tk.Tk()
    window.withdraw()
    console = module.Console(window, OUTPUT)
    original = None

    def records():
        return sorted(OUTPUT.glob('逐图结果/*/*/完成记录.json'))

    def until(condition, timeout, label):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            window.update()
            if condition():
                return
            if any(item['类型'] == '错误' for item in messages):
                raise AssertionError(f'{label}：控制台错误 {messages}')
            time.sleep(0.04)
        raise TimeoutError(label)

    try:
        env = os.environ.copy()
        env['PYTHONIOENCODING'] = 'utf-8'
        command = [sys.executable, '-u', str(ROOT / '运行脚本/论文协议完整评价.py'),
                   '--结果目录', str(OUTPUT), '--线程', '8', '--数量', '4']
        with (OUTPUT / '运行输出.log').open('ab') as log:
            original = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=log,
                                        stderr=subprocess.STDOUT, creationflags=0)
        until(lambda: len(records()) >= 1, 150, '等待首张真实推理及完成记录提交')
        console.pause()
        until(lambda: original.poll() is not None and not console.running(), 80, '等待第一次图像边界暂停')
        assert original.returncode == 0, '初次进程未正常退出'
        state = read(OUTPUT / '实时状态.json')
        assert state['状态'] == '已暂停', state
        assert 1 <= state['已完成'] < 4, state
        first = records()[0]
        first_record = read(first)
        artifacts = {str(first): sha(first)}
        artifacts.update({str(OUTPUT / name): sha(OUTPUT / name)
                          for name in first_record['保存文件']})
        report['步骤'].append({'事件': '首张完成后请求暂停', '状态': state['状态'],
                               '已完成': state['已完成'], '初次进程PID': original.pid,
                               '初次进程退出码': original.returncode,
                               '已保存首条记录SHA256': sha(first)})
        print('第一次暂停通过', state['已完成'], '/4', flush=True)

        # 真正调用修改后的 GUI 控制方法：先恢复，再在新进程尚未结束暂停时立即继续。
        console.resume()
        assert console.child is not None, '继续按钮没有创建新评价进程'
        second_pid = console.child.pid
        console.pause()
        assert (OUTPUT / '请求暂停.txt').exists(), '第二次暂停请求未创建'
        console.resume()
        assert console.pending_resume is True, '尚未暂停结束的继续请求没有排队'
        report['步骤'].append({'事件': 'GUI继续后再次暂停并立即继续', '第二进程PID': second_pid,
                               '自动继续请求已排队': console.pending_resume})
        until(lambda: console.child is not None and console.child.pid != second_pid,
              150, '等待暂停结束后控制台自动续跑')
        final_pid = console.child.pid
        assert not (OUTPUT / '请求暂停.txt').exists(), '排队继续后未清除暂停请求'
        print('排队继续通过', final_pid, flush=True)
        until(lambda: (OUTPUT / '完成核验.json').exists(), 150, '等待四图评价全部完成')
        until(lambda: not console.running(), 90, '等待完成后的汇报脚本及进程正常退出')
        final = read(OUTPUT / '完成核验.json')
        assert final['样本数'] == final['目标'] == 4, final
        assert final['状态'] == '冒烟评价已完成', final
        assert len(records()) == 4, '完成记录数量不是4'
        assert all(sha(path) == digest for path, digest in artifacts.items()), '先前已完成首条记录或输出被修改'
        after = {str(path): sha(path) for path in protected}
        assert before == after, '正式实验保护文件或评价源码发生变化'
        identity = read(OUTPUT / '实验身份.json')
        assert identity['数量限制'] == 4 and identity['线程'] == 8
        report['步骤'].append({'事件': '继续到全部完成', '最终进程PID': final_pid,
                               '样本数': len(records()), '状态': final['状态'],
                               '首条记录及所有输出SHA256不变': True,
                               '正式身份清单及评价源码SHA256不变': True,
                               '启动历史数量': len(list((OUTPUT / '启动历史').glob('*.json')))})
        report['结论'] = 'PASS'
        report['消息框'] = messages
        report['首样本文件校验'] = artifacts
        report['正式保护文件校验'] = before
        report['控制台SHA256'] = sha(controller_path)
    except BaseException:
        report['结论'] = 'FAIL'
        report['错误'] = traceback.format_exc()
        report['消息框'] = messages
        if console.running():
            (OUTPUT / '请求暂停.txt').write_text('集成测试出现异常，请安全暂停。', encoding='utf-8')
        raise
    finally:
        report['结束时间'] = time.strftime('%Y-%m-%d %H:%M:%S %z')
        (OUTPUT / '控制台集成测试报告.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        window.destroy()
        print(json.dumps(report, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
