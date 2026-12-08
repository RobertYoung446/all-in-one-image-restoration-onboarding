"""短暂测量完整 PromptIR 的 CPU 训练速度，不保存或覆盖实验权重。"""
import ctypes
import gc
from pathlib import Path
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
from 公共工具 import ROOT, DATA, setup, make_model, read_rgb, tensor, dump, git_head, UPSTREAM


def peak_memory_gib():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ['PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage']]
    data = Counters()
    data.cb = ctypes.sizeof(data)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if ctypes.windll.psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
        return data.PeakWorkingSetSize / 1024**3
    return None


def main():
    setup(8)
    image_path = sorted((DATA / '去噪/训练/BSD400').glob('*.jpg'))[0]
    image = read_rgb(image_path)
    records = []
    dest = ROOT / '04_PromptIR实验/正式图块CPU训练测速.json'
    header = {'时间': datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M'),
              '设备': 'cpu', 'CUDA可用': torch.cuda.is_available(), 'PyTorch': torch.__version__,
              '线程': 8, '模型': '完整官方PromptIR(decoder=True)，FP32',
              '上游commit': git_head(UPSTREAM), '批大小': 1, '预热步数': 1, '实测步数': 3,
              '优化器': 'AdamW lr=2e-4', '损失': 'L1', '样本': str(image_path),
              '限制': '同一真实样本短暂测速，计前向/反向/优化器更新；不含读图、周期验证、保存、采样重复和长时间热降频。不是充分训练，也不是官方batch=8速度。',
              '记录': records}
    for size in [32, 64, 128]:
        gc.collect()
        model = make_model(seed=42).cpu().train()
        optim = torch.optim.AdamW(model.parameters(), lr=2e-4)
        criterion = torch.nn.L1Loss()
        gt = image[:size, :size]
        rng = np.random.default_rng(42)
        inp = np.clip(gt + rng.normal(size=gt.shape)*25, 0, 255).astype(np.uint8)
        x, y = tensor(inp), tensor(gt)
        initial = model.patch_embed.proj.weight.detach().clone()
        times, losses = [], []
        for step in range(4):
            start = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            output = model(x)
            loss = criterion(output, y)
            if not torch.isfinite(loss):
                raise RuntimeError('训练loss非有限值')
            loss.backward()
            optim.step()
            elapsed = time.perf_counter() - start
            if step:
                times.append(elapsed)
                losses.append(float(loss.item()))
            print(f'完整模型，{size}×{size}，步骤{step+1}/4，{elapsed:.3f}秒，loss={loss.item():.5f}', flush=True)
        delta = float((model.patch_embed.proj.weight.detach() - initial).abs().max())
        assert delta > 0, '主干参数未发生更新'
        records.append({'图块': size, '各步秒数': times, '均值秒每步': float(np.mean(times)),
                        '中位数秒每步': float(np.median(times)), '主干最大参数变化': delta,
                        '各步L1': losses, '累计进程峰值工作集GiB': peak_memory_gib()})
        dump(dest, header)
        del optim, model, output, loss, x, y
    print('正式图块训练测速保存：', dest, flush=True)


if __name__ == '__main__':
    main()
