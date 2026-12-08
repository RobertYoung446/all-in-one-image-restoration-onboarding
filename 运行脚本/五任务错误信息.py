"""将子进程的真实报错传给控制台，避免只剩退出码。"""
from pathlib import Path
import json,re
from 中文训练控制台 import shared_json,shared_text

def last_error(text):
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    pattern=r'^(?:[\w.]*Error|[\w.]*Exception):\s*'
    errors=[s for s in lines if re.match(pattern,s)]
    return errors[-1] if errors else (lines[-1] if lines else '未获取到具体错误，请打开运行日志')

def child_error(control,pid,offset=0):
    control=Path(control); path=control/'阶段错误详情.json'
    try:
        detail=shared_json(path) or {}
        if detail.get('进程PID')==pid: return detail
    except (OSError,ValueError): pass
    try:
        text=shared_text(control/'批次运行输出.log')
        # 日志起点以字节记录；即使边界切在UTF8中间，也只舍弃该字符。
        recent=text.encode('utf-8')[offset:].decode('utf-8',errors='replace')
        return {'原因':last_error(recent),'日志':str(control/'批次运行输出.log')}
    except OSError: return {'原因':'子进程异常退出，未读取到详细日志','日志':str(control/'批次运行输出.log')}

def display_error(state,control):
    if state.get('状态')!='异常退出': return ''
    if state.get('错误原因'): return state['错误原因']
    try: return last_error(shared_text(Path(control)/'批次运行输出.log'))
    except OSError: return state.get('错误','未能读取错误详情')
