"""五任务独立手动控制台；2分钟刷新，保存暂停/继续，不按时间限额停止。"""
from 五任务实验公共 import *
import subprocess,sys,tkinter as tk
from tkinter import ttk,messagebox
from 中文训练控制台 import shared_json,recorded_process_alive
import CDD评价控制 as cdd_control
from 五任务错误信息 import display_error
class Window:
    def __init__(self):
        self.root=tk.Tk(); self.root.title('图像复原：五任务与CDD实验控制台'); self.root.geometry('1100x800')
        f=ttk.Frame(self.root,padding=18); f.pack(fill='both',expand=True)
        ttk.Label(f,text='五任务实验与CDD完整评价控制台',font=('Microsoft YaHei',20)).pack(anchor='w')
        self.pipeline=ttk.Label(f,text='完整GoPro/LOLv1准备 → 数据核验 → 从零训练 → 五任务完整测试 → 汇报保存'); self.pipeline.pack(anchor='w',pady=10)
        b=ttk.Frame(f); b.pack(fill='x')
        self.start=ttk.Button(b,text='开始 / 继续五任务实验',command=self.resume); self.start.pack(side='left',padx=4)
        self.pause_button=ttk.Button(b,text='保存并暂停五任务',command=self.pause); self.pause_button.pack(side='left',padx=4)
        ttk.Button(b,text='立即刷新',command=self.refresh).pack(side='left',padx=4)
        ttk.Button(b,text='打开中文结果目录',command=lambda:os.startfile(BASE)).pack(side='left',padx=4)
        ttk.Button(b,text='查看执行说明',command=lambda:os.startfile(ROOT/'06_实验报告/五任务基础实验_从这里看.md')).pack(side='left',padx=4)
        self.log_button=ttk.Button(b,text='查看运行日志',command=self.open_error); self.log_button.pack(side='left',padx=4)
        cb=ttk.LabelFrame(f,text='CDD完整评价与汇报：独立暂停 / 继续',padding=6); cb.pack(fill='x',pady=(12,0))
        self.cdd_pause=ttk.Button(cb,text='暂停CDD评价与汇报',command=self.pause_cdd); self.cdd_pause.pack(side='left',padx=5)
        self.cdd_resume=ttk.Button(cb,text='继续CDD评价与汇报',command=self.resume_cdd); self.cdd_resume.pack(side='left',padx=5)
        self.cdd_label=ttk.Label(cb,text='正在读取CDD状态'); self.cdd_label.pack(side='left',padx=12)
        self.error_box=ttk.Frame(f); self.error_label=ttk.Label(self.error_box,text='',foreground='#b42318',wraplength=1010); self.error_label.pack(anchor='w')
        self.content=ttk.Frame(f); self.content.pack(fill='both',expand=True,pady=14)
        self.text=tk.Text(self.content,wrap='word',font=('Microsoft YaHei',11)); self.text.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(self.content,command=self.text.yview); scroll.pack(side='right',fill='y'); self.text.configure(yscrollcommand=scroll.set)
        ttk.Label(f,text='五任务与CDD分别使用各自按钮；暂停等待当前图像或写入安全完成。普通刷新2分钟，等待暂停时2秒检查。').pack(anchor='w')
        self.timer=None; self.cdd_starting_until=0; self.five_starting_until=0; self.refresh()
    def safe(self,p):
        try: return shared_json(p) or {}
        except (OSError,ValueError): return {}
    def refresh(self):
        if self.timer: self.root.after_cancel(self.timer)
        s=self.safe(CONTROL/'批次状态.json'); stage=self.safe(CONTROL/'阶段进度.json'); train=self.safe(TRAIN_OUT/'运行状态.json'); manual=self.safe(CONTROL/'训练控制/手动控制状态.json')
        active=recorded_process_alive(s) or recorded_process_alive({'进程PID':s.get('子进程PID'),'开始Unix时间':s.get('子进程开始Unix时间')}) or recorded_process_alive(manual)
        done=(OUT/'全部完成.json').exists(); label='全部完成' if done else s.get('状态','尚未开始')
        if not active and label=='运行中': label='进程已退出，请检查日志后继续'
        reason=display_error(s,CONTROL)
        self.log_button.configure(text='查看错误详情' if reason else '查看运行日志')
        if reason:
            self.error_label.configure(text='五任务失败原因：'+reason+'\n'+s.get('建议操作','修复后点击开始 / 继续；详细记录可点查看错误日志。'))
            self.error_box.pack(before=self.content,fill='x',pady=(10,0))
        else: self.error_box.pack_forget()
        lines=[f'五任务状态：{label}',f"五任务阶段：{s.get('阶段','待开始')}",f"刷新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",'']
        for name in ['GoPro','LOL训练','LOL测试']:
            d=self.safe(CONTROL/(name+'下载进度.json'))
            package={'GoPro':'去模糊完整集','LOL训练':'低光训练集','LOL测试':'低光测试集'}[name]
            verified=(BASE/'固定版本压缩包'/(package+'.核验.json')).exists()
            if verified: lines.append(name+'下载：完整包SHA核验通过')
            elif d: lines.append(f"{name}下载：{d.get('已下载字节',0)/1024**3:.2f} / {d.get('总字节',1)/1024**3:.2f} GiB；最近记录{d.get('每秒字节',0)/1024**2:.1f} MiB/秒")
        if stage.get('进程PID')==s.get('子进程PID'):
            lines.append('详细阶段：'+stage.get('阶段',''))
            if '已完成' in stage: lines.append(f"进度：{stage['已完成']} / {stage.get('目标','?')}；{stage.get('数据',stage.get('评价组',stage.get('划分','')))}")
        proof=self.safe(MANIFEST.parent/'数据完整性核验.json')
        if proof:
            lines+=['完整数据核验：'+proof.get('状态',''),f"训练清单：{proof.get('正式训练数量')}",f"完整测试：{proof.get('正式测试对数')}次；包括三个去噪噪声等级及其余四项任务"]
        cdd=cdd_control.snapshot(); starting=time.time()<self.cdd_starting_until
        self.pipeline.configure(text='数据核验 → 五任务从零训练 → 五任务完整测试 → 汇报保存；CDD已完成' if cdd['完成'] else '完整数据准备 → 数据核验 → 等待CDD完成 → 五任务从零训练与评价')
        self.cdd_label.configure(text=f"{cdd['状态']}；已保存 {cdd['已保存图像']} / 2200 张")
        self.cdd_pause.configure(state='normal' if cdd['活动'] and not cdd['等待暂停'] else 'disabled')
        self.cdd_resume.configure(state='disabled' if cdd['活动'] or cdd['完成'] or starting else 'normal')
        lines+=['',f"CDD状态：{cdd['状态']}；已保存 {cdd['已保存图像']} / 2200 张",'CDD的完整评价、文件核验与汇报均已完成；下一步由五任务流程独立推进。' if cdd['完成'] else f"CDD当前阶段：{cdd['阶段']}；完成后五任务队列才会开始模型训练。",f"五任务正式训练：{train.get('实际训练步数',0)} / {train.get('总训练步数',30000)}步",f"最后保存断点：{train.get('最后断点步数','尚未训练')}",f"平均速度：{train.get('平均每步秒') or 0:.2f}秒/步"]
        if cdd['等待暂停']: lines.append('CDD暂停请求已提交：等待当前整图完成、结果安全保存后退出并释放内存；继续按钮随后恢复。')
        if train.get('训练剩余估计秒') is not None: lines.append(f"纯训练剩余估计：{train['训练剩余估计秒']/3600:.1f}小时，另加验证/测试/暂停时间")
        if s.get('可用内存GiB') is not None: lines.append(f"可用物理内存：{s['可用内存GiB']} GiB")
        if s.get('整图内存门槛GiB') is not None: lines.append(f"当前启动门槛：训练{s.get('训练内存门槛GiB',7)} GiB；整图检查与评价{s['整图内存门槛GiB']} GiB空闲内存")
        if s.get('阶段')=='等待足够空闲内存':
            lines.append(f"等待用途：{s.get('等待用途','整图计算')}；预设安全门槛：{s.get('所需可用内存GiB','待读取')} GiB空闲内存")
            lines.append('这是资源等待，已保存的训练断点和数据核验结果保留。释放不用的应用占用后，后台每30秒重新检查并自动接续。')
        if paused(): lines.append('已请求暂停，等待当前下载块/训练步骤/图像安全保存后退出。')
        if reason: lines.append('五任务具体错误：'+reason)
        lines+=['',f'数据、进度和测试结果：{BASE}',f'训练日志与验证：{TRAIN_OUT}',f'权重：{WEIGHTS}','','完整官方PromptIR，全部三层提示，从零训练。单种子CPU有限预算基础实验，不代表论文收敛预算。','GoPro采用作者发布包，LOLv1为第三方公开镜像。所有本项目新增目录使用中文。']
        self.text.configure(state='normal'); self.text.delete('1.0','end'); self.text.insert('1.0','\n'.join(lines)); self.text.configure(state='disabled')
        five_starting=time.time()<self.five_starting_until
        self.start.configure(state='disabled' if active or done or five_starting else 'normal'); self.pause_button.configure(state='normal' if active else 'disabled')
        self.timer=self.root.after(2000 if paused() and active or cdd['等待暂停'] or starting or five_starting else 120000,self.refresh)
    def open_error(self):
        path=CONTROL/'阶段错误详情.json'
        state=self.safe(CONTROL/'批次状态.json'); detail=self.safe(path)
        if state.get('状态')!='异常退出' or detail.get('进程PID')!=state.get('失败子进程PID') or not path.exists(): path=CONTROL/'批次运行输出.log'
        subprocess.Popen(['notepad.exe',str(path)])
    def pause_cdd(self):
        try: cdd_control.request_pause(); self.refresh()
        except Exception as e: messagebox.showerror('CDD暂停失败',str(e))
    def resume_cdd(self):
        try:
            pid=cdd_control.resume()
            if pid: self.cdd_starting_until=time.time()+10
            self.refresh()
        except Exception as e: messagebox.showerror('CDD继续失败',str(e))
    def resume(self):
        try:
            CONTROL.mkdir(parents=True,exist_ok=True)
            with (CONTROL/'启动日志.log').open('a',encoding='utf-8') as log:
                subprocess.Popen([sys.executable,'-X','utf8','-u',str(ROOT/'运行脚本/执行五任务基础实验.py'),'--继续'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            self.five_starting_until=time.time()+10; self.start.configure(state='disabled'); self.root.after(2000,self.refresh)
        except Exception as e: messagebox.showerror('启动失败',str(e))
    def pause(self):
        atomic_bytes(CONTROL/'请求暂停.txt','用户保存暂停'.encode('utf-8'))
        s=self.safe(CONTROL/'训练控制/手动控制状态.json')
        if s and recorded_process_alive(s): atomic_json(CONTROL/'训练控制/暂停请求.json',{'进程PID':s['进程PID'],'控制令牌':s['控制令牌'],'实验编号':EXP})
        self.refresh()
    def run(self): self.root.mainloop()
if __name__=='__main__': Window().run()
