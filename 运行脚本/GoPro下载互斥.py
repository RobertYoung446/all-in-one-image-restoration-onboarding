"""同一GoPro压缩包仅允许一个下载写入者；进程退出时由Windows释放锁。"""
from contextlib import contextmanager
import os,time
from 五任务实验公共 import CONTROL

@contextmanager
def archive_lock(wait=False,check=lambda:None):
    import msvcrt
    CONTROL.mkdir(parents=True,exist_ok=True)
    with (CONTROL/'GoPro下载互斥锁.bin').open('a+b') as f:
        f.seek(0,os.SEEK_END)
        if f.tell()==0: f.write(b'0'); f.flush()
        acquired=False
        try:
            while not acquired:
                check(); f.seek(0)
                try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1); acquired=True
                except OSError:
                    if not wait: raise RuntimeError('GoPro正在被另一个下载进程写入，拒绝重复下载')
                    time.sleep(1)
            yield
        finally:
            if acquired: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
