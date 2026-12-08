"""本地合成字节流自检：强制断流续传、互斥、合并SHA，非数据集内容。"""
from 五任务实验公共 import *
import importlib.util,threading,http.server,socketserver,tempfile,concurrent.futures
spec=importlib.util.spec_from_file_location('codex_gopro_check',ROOT/'运行脚本/Codex直接下载GoPro.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def main():
    raw=bytes(range(251))*1800
    prefix=12345; requests_seen=[]; broken=[False]
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            value=self.headers['Range'].removeprefix('bytes='); a,b=map(int,value.split('-')); requests_seen.append((a,b))
            content=raw[a:b+1]
            self.send_response(206); self.send_header('Content-Range',f'bytes {a}-{b}/{len(raw)}'); self.send_header('Content-Length',str(len(content))); self.end_headers()
            if not broken[0] and a==prefix:
                broken[0]=True; self.wfile.write(content[:65536]); self.wfile.flush(); self.close_connection=True
            else: self.wfile.write(content)
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    root=BASE/'Codex直接下载/本地字节流自检'; root.mkdir(parents=True,exist_ok=True)
    module.DIRECT=root; module.PARTS=root/'分段数据'; module.PARTS.mkdir(exist_ok=True)
    # 每次使用独立目录；保留上次自检记录。
    work=Path(tempfile.mkdtemp(prefix='核验_',dir=root)); module.PARTS=work/'分段数据'; module.PARTS.mkdir()
    module.TARGET=work/'合成前缀.zip'; module.TARGET.write_bytes(raw[:prefix]); module.DIRECT=work; module.OWNER=work/'状态.json'
    module.ENTRY={'字节':len(raw),'SHA256':hashlib.sha256(raw).hexdigest(),'版本':'合成自检'}
    module.SOURCE=f'http://127.0.0.1:{server.server_port}/bytes'
    original_session=module.session
    def local_session():
        s=original_session(); s.trust_env=False; return s
    module.session=local_session
    module.publish=lambda stage,**values: atomic_json(work/'状态.json',{'阶段':stage,**values})
    items=[{'编号':i+1,'起点':a,'结束':min(a+131072,len(raw))-1} for i,a in enumerate(range(prefix,len(raw),131072))]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(module.download_segment,items))
        assert (prefix+65536,items[0]['结束']) in requests_seen,'必须从断流后的精确字节恢复'
        plan={'复用前缀字节':prefix,'复用前缀SHA256':sha(module.TARGET),'区间':items}
        module.assemble(plan)
        assert module.TARGET.read_bytes()==raw and sha(module.TARGET)==module.ENTRY['SHA256']
        # 完成记录重放不能重新向服务器请求。
        n=len(requests_seen)
        for item in items: module.download_segment(item)
        assert n==len(requests_seen)
        from GoPro下载互斥 import archive_lock
        blocked=False
        with archive_lock():
            try:
                with archive_lock(): pass
            except RuntimeError: blocked=True
        assert blocked
        atomic_json(root/'自检核验.json',{'状态':'PASS','用途':'本地合成字节流，非真实GoPro数据','断流后精确位置续传':True,'分段完成SHA核验':True,'复用前缀合并后逐字节一致':True,'全包SHA一致':True,'已完成段不重复请求':True,'第二下载写入者被拒绝':True,'核验时间':time.strftime('%Y-%m-%d %H:%M:%S %z')})
        print('断流续传、下载互斥、前缀复用、分段重放与合并SHA核验：PASS')
    finally: server.shutdown(); server.server_close()
if __name__=='__main__': main()
