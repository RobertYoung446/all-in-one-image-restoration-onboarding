"""完整官方 PromptIR 的短程训练/提示注入消融；不是充分收敛实验。"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from 公共工具 import (ROOT, RESOURCES, UPSTREAM, setup, make_model, tensor, array,
                     metrics, dump, write_csv, save_comparison, sha256, git_head, read_rgb)


class PairedDataset(Dataset):
    def __init__(self, rows, patch, seed):
        self.rows, self.patch = rows, patch
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        gt = read_rgb(row['清晰图'])
        inp = read_rgb(row['退化图']) if row.get('退化图') else gt.copy()
        if inp.shape != gt.shape:
            raise ValueError(f'尺寸不一致: {row}')
        h, w = gt.shape[:2]
        if min(h, w) < self.patch:
            raise ValueError('原始图小于训练图块，拒绝静默缩放')
        y = int(self.rng.integers(0, h-self.patch+1))
        x = int(self.rng.integers(0, w-self.patch+1))
        gt, inp = gt[y:y+self.patch, x:x+self.patch], inp[y:y+self.patch, x:x+self.patch]
        if row['任务'] == '去噪':
            inp = np.clip(inp + self.rng.normal(size=inp.shape)*row.get('噪声',25), 0,255).astype(np.uint8)
        return tensor(inp).squeeze(0), tensor(gt).squeeze(0), idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--配置', required=True)
    args = p.parse_args()
    cfg_path = Path(args.配置).resolve()
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    manifest = json.loads((ROOT / cfg['数据清单']).read_text(encoding='utf-8-sig'))
    device = setup(cfg.get('线程', 4))
    seed = cfg['随机种子']
    model = make_model(tuple(cfg['启用提示层']), seed).to(device)
    trainset = PairedDataset(manifest['训练'], cfg['图块'], seed)
    # 顺序轮换各任务，避免极少步数的随机抽样漏掉某一类。
    loader = DataLoader(trainset, batch_size=cfg['批大小'], shuffle=False, num_workers=0)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['学习率'])
    criterion = torch.nn.L1Loss()
    exp = cfg['实验编号']
    out = ROOT / '05_实验结果/记录' / exp
    figs = ROOT / '05_实验结果/图片' / exp
    ckpt_dir = RESOURCES / '模型权重/本机短程训练' / exp
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dump(out / '实际配置.json', cfg)
    dump(out / '实际数据清单.json', manifest)
    snapshots = out / '源码快照'
    snapshots.mkdir(parents=True, exist_ok=True)
    for name in ['本机短程训练.py', '公共工具.py']:
        (snapshots / name).write_bytes((ROOT / '运行脚本' / name).read_bytes())
    dump(out / '运行状态.json', {'状态':'运行中','计划步数':cfg['训练步数'],'范围':cfg['范围说明']})
    # 官方模型包含未进入 forward 的历史层；检查真实有梯度的主干更新。
    initial = model.patch_embed.proj.weight.detach().clone()
    history, consumed = [], []
    started = time.perf_counter()
    model.train()
    iterator = iter(loader)
    for step in range(1, cfg['训练步数']+1):
        try:
            inp, gt, indices = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            inp, gt, indices = next(iterator)
        t = time.perf_counter()
        optim.zero_grad(set_to_none=True)
        pred = model(inp.to(device))
        loss = criterion(pred, gt.to(device))
        if not torch.isfinite(loss):
            raise RuntimeError('loss非有限值')
        loss.backward()
        optim.step()
        elapsed = time.perf_counter()-t
        ids = indices.tolist()
        consumed.extend(ids)
        history.append({'步数':step,'L1损失':float(loss.item()),'耗时秒':elapsed,
                        '任务':','.join(manifest['训练'][i]['任务'] for i in ids)})
        write_csv(out/'训练日志.csv',history)
        if step == 1 or step % 5 == 0 or step == cfg['训练步数']:
            print(exp,'训练',step,'/',cfg['训练步数'],'loss',round(loss.item(),6),'秒',round(elapsed,3),flush=True)
    delta = float((model.patch_embed.proj.weight.detach()-initial).abs().max())
    if delta <= 0:
        raise RuntimeError('没有发生参数更新')
    ckpt = ckpt_dir/'训练权重.pth'
    state = {'state_dict':model.state_dict(),'optimizer_states':optim.state_dict(),
             'config':cfg,'step':cfg['训练步数']}
    torch.save(state,ckpt)
    # 真正从磁盘重新加载，验证 checkpoint 可用于后续推理。
    reloaded = torch.load(ckpt,map_location=device,weights_only=True)
    model.load_state_dict(reloaded['state_dict'],strict=True)
    optim.load_state_dict(reloaded['optimizer_states'])
    del reloaded, state
    model.eval()
    rows = []
    rng = np.random.default_rng(2026)
    for idx,row in enumerate(manifest['测试']):
        gt = read_rgb(row['清晰图'])
        inp = read_rgb(row['退化图']) if row.get('退化图') else gt.copy()
        h,w = gt.shape[:2]
        crop = cfg['测试裁剪']
        ch,cw = min(h-h%16,crop),min(w-w%16,crop)
        y,x=(h-ch)//2,(w-cw)//2
        gt,inp=gt[y:y+ch,x:x+cw],inp[y:y+ch,x:x+cw]
        if row['任务']=='去噪':
            inp=np.clip(inp+rng.normal(size=inp.shape)*row.get('噪声',25),0,255).astype(np.uint8)
        with torch.inference_mode():
            pred=array(model(tensor(inp).to(device)))
        truth=gt.astype(np.float32)/255
        degraded=inp.astype(np.float32)/255
        before,after=metrics(degraded,truth),metrics(pred,truth)
        rows.append({'实验编号':exp,'任务':row['任务'],'图像':Path(row['清晰图']).name,
                     '高度':ch,'宽度':cw,'输入PSNR':before['PSNR'],'复原PSNR':after['PSNR'],
                     '输入SSIM':before['SSIM'],'复原SSIM':after['SSIM']})
        save_comparison(figs/f'{idx+1:02d}_{row["任务"]}_对比.png',degraded,pred,truth,
                        f'{exp} PSNR {after["PSNR"]:.2f}')
        print(exp,'测试',row['任务'],'PSNR',round(after['PSNR'],3),flush=True)
    write_csv(out/'逐图指标.csv',rows)
    summaries=[]
    for task in dict.fromkeys(r['任务'] for r in rows):
        group=[r for r in rows if r['任务']==task]
        summaries.append({'实验编号':exp,'任务':task,'样本数':len(group),
                          **{k:float(np.mean([r[k] for r in group])) for k in ['输入PSNR','复原PSNR','输入SSIM','复原SSIM']}})
    write_csv(out/'汇总指标.csv',summaries)
    dump(out/'运行元数据.json',{'状态':'已完成','范围':cfg['范围说明'],'配置':cfg,
         '配置SHA256':sha256(cfg_path),'权重':str(ckpt),'权重SHA256':sha256(ckpt),
         '上游commit':git_head(UPSTREAM),'本项目HEAD':git_head(ROOT),
         '源码状态':'未提交变更，实际源码快照在本记录目录内',
         '脚本SHA256':sha256(Path(__file__)),'公共工具SHA256':sha256(ROOT/'运行脚本/公共工具.py'),
         '参数量':sum(p.numel() for p in model.parameters()),'设备':str(device),
         'PyTorch':torch.__version__,'实际训练步数':cfg['训练步数'],
         '实际训练样本索引':consumed,'实际覆盖任务':sorted(set(manifest['训练'][i]['任务'] for i in consumed)),
         '主干权重最大变化':delta,'保存及重载验证':'PASS','总耗时秒':time.perf_counter()-started,
         '消融定义':'将未启用层的生成提示置零，保留全部交互与降维层；不是删除完整 Prompt Block',
         '限制':'完整官方网络、小图块、短程、单seed、少量测试；不能宣称充分收敛或论文指标复现'})
    dump(out/'运行状态.json',{'状态':'已完成','实际训练步数':cfg['训练步数'],'测试次数':len(rows)})


if __name__=='__main__':
    main()
