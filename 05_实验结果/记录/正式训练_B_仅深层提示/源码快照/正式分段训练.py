"""完整官方 PromptIR 的 CPU 正式分段训练。停止后保存断点，不自动续训或关机。"""
import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
import torch

from 公共工具 import (ROOT, RESOURCES, UPSTREAM, make_model, read_rgb,
                    tensor, array, metrics, resolve_data, save_comparison)


LOG_FIELDS = ['步数', '任务', '训练索引', '噪声', 'L1损失', '学习率', '耗时秒']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def atomic_checkpoint(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + f'.{os.getpid()}.临时')
    try:
        with temp.open('wb') as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == 'nt':
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel.OpenProcess(0x1000, 0, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = ctypes.c_uint32()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ExperimentLock:
    def __init__(self, path):
        self.path = Path(path)
        self.owned = False

    def __enter__(self):
        for _ in range(2):
            try:
                fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            except FileExistsError:
                try:
                    previous = json.loads(self.path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    raise RuntimeError(f'训练锁无法读取，拒绝重复启动：{self.path}')
                if pid_alive(int(previous.get('进程PID', 0))):
                    raise RuntimeError(f'此实验已有活动训练进程：{previous}')
                self.path.unlink()
                continue
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump({'进程PID': os.getpid(), '创建Unix时间': time.time()}, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            self.owned = True
            return self
        raise RuntimeError('无法取得独占训练锁')

    def __exit__(self, exc_type, exc, tb):
        if self.owned:
            self.path.unlink(missing_ok=True)


class BalancedSampler:
    """按任务循环；各任务独立无放回遍历，采样由全局步数确定。"""
    def __init__(self, train, seed, batch):
        self.train, self.seed, self.batch = train, int(seed), int(batch)
        preferred = ['去噪', '去雨', '去雾']
        self.tasks = [t for t in preferred if t in train] + [t for t in train if t not in preferred]
        self.cache = {}
        if not self.tasks or any(not train[t] for t in self.tasks):
            raise ValueError('训练任务不能为空')

    def at(self, completed_steps):
        task_id = completed_steps % len(self.tasks)
        task = self.tasks[task_id]
        ordinal = completed_steps // len(self.tasks)
        n = len(self.train[task])
        indices = []
        for b in range(self.batch):
            epoch, position = divmod(ordinal * self.batch + b, n)
            key = (task_id, epoch)
            if key not in self.cache:
                # 只缓存每个任务当前的排列；重启时由种子完全重建。
                self.cache = {k: v for k, v in self.cache.items() if k[0] != task_id}
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, task_id, epoch, 1001]))
                self.cache[key] = rng.permutation(n)
            indices.append(int(self.cache[key][position]))
        sigma = [15, 25, 50][ordinal % 3] if task == '去噪' else None
        return task, indices, sigma


def sample_pair(row, patch, seed, global_step, batch_index, sigma):
    gt = read_rgb(row['清晰图'])
    inp = read_rgb(row['退化图']) if row.get('退化图') else gt.copy()
    if inp.shape != gt.shape:
        raise ValueError(f'输入与清晰图尺寸不一致：{row}')
    h, w = gt.shape[:2]
    if min(h, w) < patch:
        raise ValueError(f'图像小于 {patch} 图块，拒绝静默缩放：{row}')
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), global_step, batch_index, 2003]))
    y, x = int(rng.integers(h-patch+1)), int(rng.integers(w-patch+1))
    gt, inp = gt[y:y+patch, x:x+patch], inp[y:y+patch, x:x+patch]
    if bool(rng.integers(2)):
        gt, inp = gt[::-1], inp[::-1]
    if bool(rng.integers(2)):
        gt, inp = gt[:, ::-1], inp[:, ::-1]
    if bool(rng.integers(2)):
        gt, inp = gt.transpose(1, 0, 2), inp.transpose(1, 0, 2)
    if sigma is not None:
        inp = np.clip(inp.astype(np.float32) + rng.normal(0, sigma, inp.shape), 0, 255).astype(np.uint8)
    return tensor(np.ascontiguousarray(inp)).squeeze(0), tensor(np.ascontiguousarray(gt)).squeeze(0)


def validation_pair(row, crop, index, seed):
    gt = read_rgb(row['清晰图'])
    inp = read_rgb(row['退化图']) if row.get('退化图') else gt.copy()
    if gt.shape != inp.shape:
        raise ValueError(f'验证输入与目标尺寸不一致：{row}')
    h, w = gt.shape[:2]
    ch, cw = min(crop, h-h % 16), min(crop, w-w % 16)
    if min(ch, cw) < 16:
        raise ValueError('验证图过小')
    y, x = (h-ch)//2, (w-cw)//2
    gt, inp = gt[y:y+ch, x:x+cw], inp[y:y+ch, x:x+cw]
    if row['任务'] == '去噪':
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), index, 9001]))
        inp = np.clip(inp.astype(np.float32) + rng.normal(0, row.get('噪声', 25), inp.shape), 0, 255).astype(np.uint8)
    return inp, gt


def validation(model, rows, crop, seed, step, out, figures):
    began = time.perf_counter()
    model.eval()
    measured, illustrated = [], set()
    with torch.inference_mode():
        for i, row in enumerate(rows):
            inp, gt = validation_pair(row, crop, i, seed)
            pred = array(model(tensor(inp)))
            truth, degraded = gt.astype(np.float32)/255, inp.astype(np.float32)/255
            before, after = metrics(degraded, truth), metrics(pred, truth)
            measured.append({'步数': step, '任务': row['任务'], '清晰图': row['清晰图'],
                             '噪声': row.get('噪声', ''), '高度': gt.shape[0], '宽度': gt.shape[1],
                             '输入PSNR': before['PSNR'], '复原PSNR': after['PSNR'],
                             '输入SSIM': before['SSIM'], '复原SSIM': after['SSIM']})
            if row['任务'] not in illustrated:
                save_comparison(figures / f'步数{step:06d}_{row["任务"]}_验证对比.png', degraded, pred,
                                truth, f'独立验证 步数 {step} PSNR {after["PSNR"]:.2f}')
                illustrated.add(row['任务'])
    summaries = []
    for task in dict.fromkeys(r['任务'] for r in measured):
        group = [r for r in measured if r['任务'] == task]
        summaries.append({'步数': step, '任务': task, '样本数': len(group),
                          **{k: float(np.mean([r[k] for r in group])) for k in
                             ['输入PSNR', '复原PSNR', '输入SSIM', '复原SSIM']}})
    for filename, data in [('逐图指标.csv', measured), ('汇总指标.csv', summaries)]:
        p = out / f'独立验证_步数{step:06d}' / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    score = float(np.mean([r['复原PSNR'] for r in summaries]))
    if not math.isfinite(score):
        raise RuntimeError('验证平均 PSNR 非有限值')
    elapsed = time.perf_counter()-began
    atomic_json(out / f'独立验证_步数{step:06d}' / '验证说明.json',
                {'用途': '独立验证集选择最佳权重；未读取正式测试集', '步数': step,
                 '按任务平均PSNR': score, '耗时秒': elapsed, '图块': crop})
    model.train()
    return score, elapsed


def learning_rate(cfg, step):
    maximum, minimum = float(cfg['学习率']), float(cfg['最低学习率'])
    warmup, total = int(cfg['预热步数']), int(cfg['总训练步数'])
    if warmup and step <= warmup:
        return maximum * step / warmup
    progress = min(1.0, max(0.0, (step-warmup)/max(1, total-warmup)))
    return minimum + (maximum-minimum) * (1+math.cos(math.pi*progress))/2


def reconcile_log(path, checkpoint_step):
    """崩溃后丢弃尚未进入 checkpoint 的 CSV 尾部，一次线性扫描。"""
    if not path.exists():
        with path.open('w', encoding='utf-8-sig', newline='') as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()
        return
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != LOG_FIELDS:
            raise RuntimeError('已有训练日志列不匹配')
        rows = [r for r in reader if int(r['步数']) <= checkpoint_step]
    if [int(r['步数']) for r in rows] != list(range(1, checkpoint_step+1)):
        raise RuntimeError('训练日志与已保存断点不一致，拒绝覆盖证据')
    temp = path.with_name(path.name + '.恢复临时')
    with temp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def run(args):
    cfg_path = Path(args.配置).resolve()
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    manifest_path = Path(cfg['数据清单'])
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    train, val = manifest['训练'], manifest['验证']
    total, patch, batch = int(cfg['总训练步数']), int(cfg['图块']), int(cfg['批大小'])
    if total < 1 or patch < 16 or patch % 16 or batch < 1:
        raise ValueError('步数/图块/批大小配置不合法：图块必须是正的 16 倍数')
    if not val or set(r['任务'] for r in val) != set(train):
        raise ValueError('独立验证集必须包含全部训练任务')
    if int(cfg['保存间隔']) < 1 or int(cfg['验证间隔']) < 1:
        raise ValueError('保存/验证间隔必须为正整数')
    # 清单预检路径；完整图像读取和尺寸检查在真正采样时完成。
    for row in [r for group in train.values() for r in group] + val:
        for field in ['清晰图', '退化图']:
            if row.get(field) and not resolve_data(row[field]).is_file():
                raise FileNotFoundError(row[field])
    exp = str(cfg['实验编号'])
    if not exp or any(c in exp for c in '/\\:') or exp in ('.', '..'):
        raise ValueError('实验编号只能是目录名')
    segment_name = args.实验段名 or '未命名分段'
    if not segment_name or any(c in segment_name for c in '/\\:') or segment_name in ('.', '..'):
        raise ValueError('实验段名只能是目录名')
    out = ROOT / '05_实验结果/记录' / exp
    figures = ROOT / '05_实验结果/图片' / exp
    weights = RESOURCES / '模型权重/正式分段训练' / exp
    out.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    identity = {'配置SHA256': digest(cfg_path), '数据清单SHA256': digest(manifest_path),
                '训练脚本SHA256': digest(__file__),
                '公共工具SHA256': digest(ROOT / '运行脚本/公共工具.py'),
                '官方模型SHA256': digest(UPSTREAM / 'net/model.py')}
    with ExperimentLock(weights / '独占训练锁.json'):
        torch.set_num_threads(int(cfg['线程']))
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        seed = int(cfg['随机种子'])
        model = make_model(tuple(cfg['启用提示层']), seed).cpu().float()
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg['学习率']))
        sampler = BalancedSampler(train, seed, batch)
        latest, best_file = weights / '最新断点.pth', weights / '最佳验证.pth'
        step, best_score, last_val_step = 0, None, 0
        seen = {t: set() for t in train}
        sum_seconds, train_count, val_seconds, checkpoint_seconds = 0.0, 0, 0.0, 0.0
        last_checkpoint_step, last_checkpoint_time = 0, None
        if latest.exists():
            state = torch.load(latest, map_location='cpu', weights_only=True)
            if state.get('身份校验') != identity:
                raise RuntimeError('配置、数据清单或源码发生变化，拒绝把不同实验续写为同一实验')
            model.load_state_dict(state['state_dict'], strict=True)
            optimizer.load_state_dict(state['optimizer_state'])
            step, best_score = int(state['global_step']), state['最佳验证PSNR']
            last_val_step = int(state['最后验证步数'])
            seen = {t: set(v) for t, v in state['已见原始索引'].items()}
            torch.set_rng_state(state['CPU随机状态'])
            sum_seconds = float(state['累计训练秒'])
            train_count = int(state['累计训练步数'])
            val_seconds = float(state['最近验证秒'])
            checkpoint_seconds = float(state['最近保存秒'])
            last_checkpoint_step = step
            last_checkpoint_time = float(state['保存Unix时间'])
            del state
            print(f'{exp} 从步数 {step} 严格恢复模型、AdamW 和随机状态', flush=True)
        else:
            existing = out / '训练日志.csv'
            if existing.exists() and existing.stat().st_size > 160:
                raise RuntimeError('存在训练日志但缺少断点，拒绝静默重置')
        snapshots = out / '源码快照'
        snapshots.mkdir(exist_ok=True)
        for name in ['正式分段训练.py', '公共工具.py']:
            target = snapshots / name
            source = ROOT / '运行脚本' / name
            if target.exists() and digest(target) != digest(source):
                raise RuntimeError('已有源码快照不同，拒绝覆盖')
            target.write_bytes(source.read_bytes())
        atomic_json(out / '实际配置.json', cfg)
        atomic_json(out / '实际数据清单.json', manifest)
        atomic_json(out / '身份校验.json', identity)
        reconcile_log(out / '训练日志.csv', step)
        stop = {'请求': False}
        def signal_stop(signum, frame):
            stop['请求'] = True
        signal.signal(signal.SIGINT, signal_stop)
        signal.signal(signal.SIGTERM, signal_stop)
        segment_start_step, began = step, time.perf_counter()
        segment_start_unix = time.time()
        segment_record = out / '分段记录' / f'{segment_name}_起始步数{step:06d}_{time.time_ns()}.json'

        def coverage():
            return {t: {'唯一训练图数量': len(seen[t]), '清单图数量': len(train[t]),
                        '覆盖比例': len(seen[t])/len(train[t])} for t in train}

        def status(value, reason=None):
            avg = sum_seconds/max(1, train_count)
            remaining_seconds = avg*(total-step) if train_count else None
            record = {'状态': value, '实验编号': exp, '进程PID': os.getpid(), '设备': 'CPU FP32',
                      '实际训练步数': step, '总训练步数': total, '剩余步数': total-step,
                      '本段实际训练步数': step-segment_start_step, '最后断点步数': last_checkpoint_step,
                      '最后断点': str(latest), '最后断点Unix时间': last_checkpoint_time,
                      '平均每步秒': avg if train_count else None, '训练剩余估计秒': remaining_seconds,
                      '预计完成Unix时间': time.time()+remaining_seconds if remaining_seconds is not None else None,
                      '验证最佳按任务平均PSNR': best_score, '最后验证步数': last_val_step,
                      '各任务实际覆盖': coverage(), '本段耗时秒': time.perf_counter()-began,
                      '本段截止Unix时间': args.截止时间, '更新Unix时间': time.time(),
                      '实验段名': segment_name, '本段记录': str(segment_record),
                      '训练范围': '本机有限预算训练；达到预算不等于充分收敛',
                      '消融定义': '未启用提示生成输出置零；保留交互和降维层，不是删除整个 Prompt Block'}
            if reason:
                record['结束原因'] = reason
            atomic_json(out / '运行状态.json', record)
            atomic_json(segment_record, {
                **record, '本段开始Unix时间': segment_start_unix,
                '本段起始步数': segment_start_step,
                '本段结束Unix时间': time.time() if value != '运行中' else None})

        def save(path=latest):
            nonlocal checkpoint_seconds, last_checkpoint_step, last_checkpoint_time
            start = time.perf_counter()
            stamp = time.time()
            payload = {'格式版本': 1, 'state_dict': model.state_dict(),
                       'optimizer_state': optimizer.state_dict(), 'global_step': step,
                       '最佳验证PSNR': best_score, '最后验证步数': last_val_step,
                       '已见原始索引': {t: sorted(indices) for t, indices in seen.items()},
                       'CPU随机状态': torch.get_rng_state(), '身份校验': identity,
                       '配置': cfg, '累计训练秒': sum_seconds, '累计训练步数': train_count,
                       '最近验证秒': val_seconds, '最近保存秒': checkpoint_seconds,
                       '保存Unix时间': stamp, 'PyTorch': str(torch.__version__),
                       '采样说明': '任务循环，每任务独立无放回洗牌；增强和噪声由seed+全局步数确定'}
            atomic_checkpoint(path, payload)
            checkpoint_seconds = time.perf_counter()-start
            if path == latest:
                last_checkpoint_step, last_checkpoint_time = step, stamp

        def time_left():
            return args.截止时间-time.time() if args.截止时间 is not None else math.inf

        model.train()
        failure = None
        reason = '本段预算达到'
        log = (out / '训练日志.csv').open('a', encoding='utf-8', newline='')
        writer = csv.DictWriter(log, fieldnames=LOG_FIELDS)
        try:
            if not latest.exists():
                save()
            status('运行中')
            while step < total:
                reserve = max(20.0, checkpoint_seconds*2.5) + (sum_seconds/max(1, train_count) if train_count else 10)
                if stop['请求']:
                    reason = '收到停止信号'
                    break
                if time_left() <= reserve:
                    reason = '本段截止时间即将到达，预留保存时间'
                    break
                if args.本段步数 is not None and step-segment_start_step >= args.本段步数:
                    break
                start = time.perf_counter()
                task, indices, sigma = sampler.at(step)
                pairs = [sample_pair(train[task][i], patch, seed, step, b, sigma)
                         for b, i in enumerate(indices)]
                inp = torch.stack([p[0] for p in pairs])
                gt = torch.stack([p[1] for p in pairs])
                lr = learning_rate(cfg, step+1)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
                pred = model(inp)
                loss = torch.nn.functional.l1_loss(pred, gt)
                if not torch.isfinite(loss):
                    raise RuntimeError('训练损失非有限值')
                loss.backward()
                optimizer.step()
                step += 1
                elapsed = time.perf_counter()-start
                sum_seconds += elapsed
                train_count += 1
                seen[task].update(indices)
                writer.writerow({'步数': step, '任务': task, '训练索引': ';'.join(map(str, indices)),
                                 '噪声': sigma if sigma is not None else '', 'L1损失': float(loss.item()),
                                 '学习率': lr, '耗时秒': elapsed})
                log.flush()
                # 清理本步图，避免保存/验证时仍持有训练计算图。
                del pred, loss, inp, gt, pairs
                if step == 1 or step % 20 == 0:
                    print(f'{exp} 步数 {step}/{total} 任务 {task} 秒 {elapsed:.3f}', flush=True)
                if step % int(cfg['保存间隔']) == 0:
                    os.fsync(log.fileno())
                    save()
                if step % int(cfg['验证间隔']) == 0 and step > last_val_step:
                    estimated = val_seconds*1.5 if val_seconds else len(val)*max(1.0, (sum_seconds/train_count)/2)+30
                    if time_left() > estimated + max(20, checkpoint_seconds*2.5):
                        score, val_seconds = validation(model, val, int(cfg['验证裁剪']), seed,
                                                        step, out, figures)
                        last_val_step = step
                        if best_score is None or score > best_score:
                            best_score = score
                            save(best_file)
                        os.fsync(log.fileno())
                        save()
                        print(f'{exp} 独立验证 步数 {step} 平均PSNR {score:.4f}', flush=True)
                    else:
                        print(f'{exp} 截止前时间不足，本次周期验证留到后续段', flush=True)
                status('运行中')
            if step >= total:
                reason = '配置训练步数达到；收敛程度仍需分析验证曲线'
        except BaseException as exc:
            failure = exc
            reason = f'{type(exc).__name__}: {exc}'
            (out / '异常记录.txt').write_text(traceback.format_exc(), encoding='utf-8')
            print(traceback.format_exc(), file=sys.stderr, flush=True)
        finally:
            log.flush()
            os.fsync(log.fileno())
            log.close()
            # 保存仅包含最后一次成功 optimizer.step 的状态；失败半步梯度不进入 optimizer。
            try:
                save()
                terminal = '失败，断点已保存' if failure else ('预算训练结束' if step >= total else '分段暂停')
                status(terminal, reason)
                atomic_json(out / '运行元数据.json', {
                    '状态': terminal, '实际训练步数': step, '本段实际训练步数': step-segment_start_step,
                    '断点': str(latest), '最佳验证权重': str(best_file) if best_file.exists() else None,
                    '配置': cfg, '身份校验': identity, '各任务实际覆盖': coverage(),
                    '最佳验证PSNR': best_score, '最后验证步数': last_val_step,
                    '参数量': sum(p.numel() for p in model.parameters()), '设备': 'CPU FP32',
                    '范围': '完整官方网络，随机初始化，按配置预算训练；未据此宣称充分收敛',
                    '最后结束原因': reason, '更新时间Unix': time.time()})
            except BaseException as saving_error:
                (out / '保存失败.txt').write_text(traceback.format_exc(), encoding='utf-8')
                print(f'保存失败：{saving_error}', file=sys.stderr, flush=True)
                if failure is None:
                    failure = saving_error
        if failure:
            raise failure
        print(f'{exp} {reason}，实际步数 {step}，断点 {latest}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--配置', required=True)
    parser.add_argument('--截止时间', type=float, default=None, help='Unix 秒；达到前保存断点并停止')
    parser.add_argument('--本段步数', type=int, default=None, help='本次额外训练步数上限，供小规模验证')
    parser.add_argument('--实验段名', default=None, help='例如 第一段；另存独立的段开始/结束证据')
    args = parser.parse_args()
    if args.本段步数 is not None and args.本段步数 < 0:
        parser.error('本段步数不能小于零')
    run(args)


if __name__ == '__main__':
    main()
