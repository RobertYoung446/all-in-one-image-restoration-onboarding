"""读取动态进度文件，开启Windows共享权限并尽快关闭读取句柄。"""
import os
from pathlib import Path


def read_bytes_shared(path):
    path = Path(path)
    if os.name != 'nt':
        return path.read_bytes()
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                   wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # READ | WRITE | DELETE共享；不同Windows替换API仍可能需要写入方重试。
    handle = kernel.CreateFileW(str(path.resolve()), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(descriptor, 'rb') as stream:
        return stream.read()


def read_text_shared(path, encoding='utf-8-sig'):
    return read_bytes_shared(path).decode(encoding)
