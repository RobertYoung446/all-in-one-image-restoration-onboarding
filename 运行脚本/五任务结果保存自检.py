"""仅32像素合成数组验证保存与指标，不构建网络、不产生正式实验成绩。"""
from 五任务实验公共 import *
from 评价五任务正式模型 import np,encode_png,encode_npy,metrics,Image
def main():
    rng=np.random.default_rng(20261020)
    gt=rng.integers(0,256,(32,32,3),dtype=np.uint8)
    pred=np.clip(gt.astype(np.float32)/255+np.float32(.00314),0,1)
    out=BASE/'控制与进度/合成数组保存自检'; out.mkdir(parents=True,exist_ok=True)
    atomic_bytes(out/'清晰数组.png',encode_png(gt)); atomic_bytes(out/'浮点数组.npy',encode_npy(pred))
    saved=np.load(out/'浮点数组.npy',allow_pickle=False)
    with Image.open(out/'清晰数组.png') as im: png_array=np.asarray(im)
    assert np.array_equal(gt,png_array) and np.array_equal(pred,saved) and saved.dtype==np.float32
    before=metrics(pred,gt.astype(np.float32)/255); after=metrics(saved,png_array.astype(np.float32)/255)
    assert before==after
    write_csv(out/'合成指标.csv',[before]); readback=csv_rows(out/'合成指标.csv')[0]
    assert all(float(readback[k])==v for k,v in before.items())
    atomic_json(out/'保存核验.json',{'状态':'PASS','用途':'合成小数组入口自检，非真实模型结果','PNG输入像素一致':True,'NPY浮点逐元素一致':True,'从磁盘复算指标完全一致':True,'CSV浮点回读一致':True,'未构建或运行模型':True})
    print('合成数组PNG/NPY/指标/CSV保存与复算：PASS',flush=True)
if __name__=='__main__': main()
