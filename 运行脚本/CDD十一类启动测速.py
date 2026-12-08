"""独立测速和优化器恢复检查；不会写入正式训练断点或正式测试指标。"""
from CDD11实验公共 import *
import sys
_dll=[]
if os.name=='nt':
    bin=Path(sys.prefix)/'Library/bin'; os.environ['PATH']=str(bin)+os.pathsep+os.environ.get('PATH',''); _dll.append(os.add_dll_directory(str(bin)))
import numpy as np, torch
from 公共工具 import make_model,read_rgb,tensor,array,metrics

def state_hash(value):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):
            h.update(str((v.dtype,tuple(v.shape))).encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str): h.update(repr(k).encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            for item in v:visit(item)
        else:h.update(repr(v).encode())
    visit(value); return h.hexdigest()

def main():
    target=BASE/'启动测速与恢复自检'; target.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    model=make_model([1,2,3],42); optim=torch.optim.AdamW(model.parameters(),lr=2e-4)
    old=Path('E:/图像复原实验资源/实验数据/CDD-11小样本/训练')
    x=tensor(read_rgb(old/'低光'/ '00009.png')[:128,:128]); y=tensor(read_rgb(old/'清晰图'/'00009.png')[:128,:128])
    seconds=[]
    def step():
        began=time.perf_counter(); optim.zero_grad(set_to_none=True); loss=torch.nn.functional.l1_loss(model(x),y)
        if not torch.isfinite(loss): raise RuntimeError('loss非有限')
        loss.backward(); optim.step(); seconds.append(time.perf_counter()-began); return float(loss.detach())
    for _ in range(3): step()
    path=target/'独立恢复检查.pth'
    torch.save({'state_dict':model.state_dict(),'optimizer_state':optim.state_dict(),'CPU随机状态':torch.get_rng_state()},path)
    expected_loss=step(); reference=state_hash([model.state_dict(),optim.state_dict(),torch.get_rng_state()])
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state['state_dict'],strict=True); optim.load_state_dict(state['optimizer_state']); torch.set_rng_state(state['CPU随机状态']); del state
    restored_loss=step()
    same=reference==state_hash([model.state_dict(),optim.state_dict(),torch.get_rng_state()])
    if not same or expected_loss!=restored_loss: raise RuntimeError('恢复后的下一步与不中断训练不一致')
    model.eval(); inp=read_rgb(old/'低光'/'00009.png'); gt=read_rgb(old/'清晰图'/'00009.png')
    h,w=inp.shape[:2]; hh,ww=h-h%16,w-w%16; top,left=(h-hh)//2,(w-ww)//2
    inp=inp[top:top+hh,left:left+ww]; gt=gt[top:top+hh,left:left+ww]
    began=time.perf_counter()
    with torch.inference_mode(): pred=array(model(tensor(inp)))
    infer_seconds=time.perf_counter()-began
    if not np.isfinite(pred).all(): raise RuntimeError('整图前向输出非有限')
    import ctypes
    from ctypes import wintypes
    class Mem(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ['PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage']]
    kernel=ctypes.WinDLL('kernel32'); kernel.GetCurrentProcess.restype=ctypes.c_void_p
    psapi=ctypes.WinDLL('psapi'); psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.POINTER(Mem),wintypes.DWORD]
    mem=Mem(); mem.cb=ctypes.sizeof(mem); psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(mem),mem.cb)
    record={'状态':'PASS','优化器及随机状态恢复后下一步逐位一致':same,'全部模型_优化器_RNG下一步SHA256':reference,'自检脚本SHA256':sha(__file__),'128图块每步秒':seconds,'整图评价尺寸':[hh,ww],
            '整图推理秒':infer_seconds,'峰值工作集字节':mem.PeakWorkingSetSize,'37059步纯训练暂估小时':sum(seconds[1:])/len(seconds[1:])*37059/3600,
            '2200次整图纯推理暂估小时':infer_seconds*2200/3600,'范围':'仅用原小样本做独立启动测速，以上不是正式实验分数'}
    atomic_json(target/'测速与恢复核验.json',record); print(json.dumps(record,ensure_ascii=False),flush=True)
    path.unlink()
if __name__=='__main__': main()
