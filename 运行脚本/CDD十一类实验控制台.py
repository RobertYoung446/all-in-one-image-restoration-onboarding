"""CDD11独立中文窗口，2分钟刷新，手动保存暂停与继续整个实验。"""
from CDD11实验公共 import *
import io, subprocess, sys, tkinter as tk
from tkinter import ttk,messagebox
from 中文训练控制台 import shared_json,shared_text,recorded_process_alive
import CDD评价控制 as cdd_control

class Window:
    def __init__(self):
        self.root=tk.Tk(); self.root.title('CDD十一类：原始模型基础实验控制台'); self.root.geometry('1060x720')
        frame=ttk.Frame(self.root,padding=16); frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='CDD-11 原始PromptIR基础实验',font=('Microsoft YaHei',19)).pack(anchor='w')
        ttk.Label(frame,text='完整官方数据 → 启动检查 → 从零训练37059步 → 11类共2200次整图测试 → 汇报').pack(anchor='w',pady=8)
        buttons=ttk.Frame(frame); buttons.pack(fill='x')
        self.start=ttk.Button(buttons,text='开始 / 继续全部实验',command=self.resume); self.start.pack(side='left',padx=4)
        self.pause_button=ttk.Button(buttons,text='保存并暂停',command=self.pause); self.pause_button.pack(side='left',padx=4)
        ttk.Button(buttons,text='立即刷新',command=self.refresh).pack(side='left',padx=4)
        ttk.Button(buttons,text='打开中文结果目录',command=lambda:os.startfile(BASE)).pack(side='left',padx=4)
        ttk.Button(buttons,text='查看使用说明',command=lambda:os.startfile(ROOT/'06_实验报告/CDD十一类基础实验_从这里看.md')).pack(side='left',padx=4)
        self.text=tk.Text(frame,wrap='word',font=('Microsoft YaHei',11),height=27); self.text.pack(fill='both',expand=True,pady=12)
        ttk.Label(frame,text='普通刷新间隔2分钟。暂停会保存断点；继续沿用同一实验。关闭此窗口，后台实验继续运行。').pack(anchor='w')
        self.timer=None; self.starting_until=0; self.refresh()
    def safe(self,p):
        try:return shared_json(p) or {}
        except (OSError,ValueError):return {}
    def refresh(self):
        if self.timer: self.root.after_cancel(self.timer)
        s=self.safe(CONTROL/'批次状态.json'); stage=self.safe(CONTROL/'阶段进度.json'); train=self.safe(TRAIN_OUT/'运行状态.json')
        control_state=cdd_control.snapshot(); active=control_state['活动']
        manual=self.safe(CONTROL/'训练控制/手动控制状态.json')
        active=active or recorded_process_alive(manual)
        done=control_state['完成']
        label=control_state['状态']
        if not active and label=='运行中':label='进程已退出，可检查日志后继续'
        lines=[f"当前状态：{label}",f"当前阶段：{s.get('阶段',stage.get('阶段','待启动'))}",f"最后刷新：{time.strftime('%Y-%m-%d %H:%M:%S')}",'']
        if stage.get('进程PID')==s.get('子进程PID'):
            lines.append('详细阶段：'+stage.get('阶段',''))
            if stage.get('已核验场景') is not None:
                lines.append(f"{stage.get('划分','')}配对核验：{stage['已核验场景']} / {stage.get('目标','?')} 场景")
            if stage.get('已完成文件') is not None:lines.append(f"{stage.get('划分','')}已解压核验：{stage['已完成文件']} 个文件")
        for label in ('训练集','测试集'):
            d=self.safe(CONTROL/(label+'下载进度.json'))
            if d:
                verified=(BASE/'官方压缩包'/(label+'.校验.json')).exists()
                lines.append(f"{label}下载："+('完整包SHA核验通过' if verified else f"{d.get('已下载字节',0)/1024**3:.2f} / {d.get('总字节',1)/1024**3:.2f} GiB；最近记录 {d.get('每秒字节',0)/1024**2:.1f} MiB/秒"))
        lines += ['',f"正式训练：{train.get('实际训练步数',0)} / {train.get('总训练步数',37059)} 步",f"已保存断点：{train.get('最后断点步数','尚未开始')} 步",f"训练平均速度：{train.get('平均每步秒') or 0:.2f} 秒/步"]
        try:
            history=list(csv.DictReader(io.StringIO(shared_text(TRAIN_OUT/'训练日志.csv'))))
            if history:
                last=history[-1]
                lines.append(f"最近任务：{last['任务']}；L1损失：{float(last['L1损失']):.6f}；学习率：{float(last['学习率']):.7f}")
        except (OSError,ValueError,KeyError): pass
        coverage=train.get('各任务实际覆盖',{})
        if coverage:
            values=[r['唯一训练图数量'] for r in coverage.values()]
            lines.append(f"11类训练编号覆盖：最少{min(values)}、最多{max(values)} / 每类1123（完整遍历三次）")
        if train.get('训练剩余估计秒') is not None: lines.append(f"纯训练剩余估计：{train['训练剩余估计秒']/3600:.1f} 小时（不含验证、测试及暂停）")
        if stage.get('进程PID')==s.get('子进程PID') and stage.get('阶段') in ('正式整图测试','最终文件SHA核验','整图启动检查'):
            lines += [f"评价/核验阶段：{stage.get('阶段')}；{stage.get('已完成',stage.get('已核验文件',0))} / {stage.get('目标','?')}",f"退化类型：{stage.get('退化类型','')}"]
        lines.append(f"正式测试已安全保存：{control_state['已保存图像']} / 2200 张；继续时核验旧结果后接续，不重新训练。")
        lines += ['',f"数据与进度：{BASE}",f"训练日志与验证：{TRAIN_OUT}",f"权重：{WEIGHTS}",f"正式测试与汇报：{OUT}",'','11类共享200个测试清晰场景；2200次评价不等于2200个独立场景。','当前为单种子、128图块、batch1的CPU有限预算基础实验，达到预算不等于充分收敛。']
        if (CONTROL/'请求暂停.txt').exists(): lines.append('已请求暂停：等待当前下载块、训练步骤或图像保存完成。')
        if s.get('错误'): lines.append('错误：'+s['错误']+'；详情见控制与进度目录的日志。')
        self.text.configure(state='normal');self.text.delete('1.0','end');self.text.insert('1.0','\n'.join(lines));self.text.configure(state='disabled')
        starting=time.time()<self.starting_until
        self.start.configure(state='disabled' if active or done or starting else 'normal');self.pause_button.configure(state='normal' if active and not control_state['等待暂停'] else 'disabled')
        self.timer=self.root.after(2000 if paused() and active or starting else 120000,self.refresh)
    def pause(self):
        try: cdd_control.request_pause(); self.refresh()
        except Exception as e: messagebox.showerror('暂停失败',str(e))
    def resume(self):
        try:
            pid=cdd_control.resume()
            if pid: self.starting_until=time.time()+10
            self.refresh()
        except Exception as e:messagebox.showerror('启动失败',str(e))
    def run(self): self.root.mainloop()
if __name__=='__main__':Window().run()
