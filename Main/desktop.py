import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from tkinter.scrolledtext import ScrolledText
import os,sys,subprocess,threading,queue,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
modes=['一键示例  /  CPU','照片文件夹  /  VGGT','已标定孔板  /  scene.json','度量深度  /  depth.json']
tips=['无需下载模型。运行 BA、合成图像孔径精化和独立的增孔回退示例。','只放拟合图。附 project.json 可尝试精化已有孔板，否则输出相对尺度观测。','选择已标定场景。检查参考孔并精化目标孔的中心和半径。','选择已配准的深度工程。逐孔审核后导出已接受的特征。']
modes.extend(['CRAFT  /  离线示例','CRAFT  /  本地 JSON 方案','CRAFT  /  在线照片','CRAFT  /  在线文本'])
tips.extend(['本机合成三视角孔板，校验 CRAFT 格式、精化和 STEP 回读。结果见 out/gear。','先选标定场景 scene.json，点击开始后再选 CRAFT 方案 plan.json。','选择含图像、掩膜和相机参数的场景。仅拟合图片发送到模型服务。','选择标定场景，点击开始后输入零件描述。审核图片保留在本机。'])
def app():
    root=tk.Tk();root.title('GEI + EAC   |   CAD 工作台   0.4.6 VISTA + CRAFT 0.9.1')
    root.geometry('850x635');root.minsize(720,560)
    style=ttk.Style();style.configure('.',font=('Microsoft YaHei UI',10))
    top=tk.Frame(root,bg='#122943');top.pack(fill='x')
    tk.Label(top,text='GEI  +  EAC     /     多视角 CAD 工作台',font=('Microsoft YaHei UI',16,'bold'),bg='#122943',fg='white',pady=16,padx=20).pack(side='left')
    f=ttk.Frame(root,padding=20);f.pack(fill='both',expand=True);f.columnconfigure(1,weight=1);f.rowconfigure(8,weight=1)
    ttk.Label(f,text='运行模式').grid(row=0,column=0,sticky='w')
    mode=ttk.Combobox(f,values=modes,state='readonly');mode.current(0);mode.grid(row=0,column=1,columnspan=2,sticky='ew')
    hint=ttk.Label(f,foreground='#126657',wraplength=650);hint.grid(row=1,columnspan=3,sticky='w',pady=9)
    vals=[tk.StringVar(value=str(x)) for x in ['',ROOT.parent/'weights/model.pt',ROOT/'results']]
    inputs=[]
    def pick(i):
        if i==2 or (i==0 and mode.current()==1):p=filedialog.askdirectory()
        else:p=filedialog.askopenfilename(filetypes=[('工程或权重','*.json' if i==0 else '*.pt')])
        if p:vals[i].set(p)
    for i,title in enumerate(['输入路径','模型权重','输出位置']):
        ttk.Label(f,text=title).grid(row=i+2,column=0,sticky='w',padx=(0,14))
        e=ttk.Entry(f,textvariable=vals[i]);e.grid(row=i+2,column=1,sticky='ew',pady=5)
        b=ttk.Button(f,text='浏览…',command=lambda i=i:pick(i));b.grid(row=i+2,column=2,padx=(8,0))
        inputs.append((e,b))
    ba=tk.BooleanVar(value=True)
    cb=ttk.Checkbutton(f,text='VGGT 后尝试 BA 相机精化',variable=ba);cb.grid(row=5,columnspan=3,sticky='w',pady=7)
    def change(*_):
        j=mode.current();hint.config(text=tips[j])
        for row,on in zip(inputs,[j not in (0,4),j==1,True]):
            for x in row:x.config(state='normal' if on else 'disabled')
        cb.config(state='normal' if j==1 else 'disabled')
    mode.bind('<<ComboboxSelected>>',change);change()
    bar=ttk.Frame(f);bar.grid(row=6,columnspan=3,sticky='ew',pady=6)
    q=queue.Queue();state={'last':None,'busy':False}
    status=ttk.Label(bar,text='就绪');status.pack(side='right')
    progress=ttk.Progressbar(f,mode='indeterminate');progress.grid(row=7,columnspan=3,sticky='ew',pady=6)
    log=ScrolledText(f,bg='#102439',fg='#dcebf6',font=('Microsoft YaHei UI',10),wrap='word',height=9,width=60,padx=10,pady=10)
    log.grid(row=8,columnspan=3,sticky='nsew')
    def work(cmd,out):
        code=1
        try:
            out.parent.mkdir(parents=True,exist_ok=True)
            with open(out.with_suffix('.log'),'w',encoding='utf8') as file:
                with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8'),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) as p:
                    for line in p.stdout:file.write(line);file.flush();q.put(line)
                    code=p.wait()
        except Exception as ex:q.put(str(ex))
        q.put(code)
    def start():
        j=mode.current();src,w,d=[v.get().strip() for v in vals]
        if not d or (j not in (0,4) and (not src or not Path(src).exists())):return messagebox.showwarning('检查路径','请先选择有效的输入和输出位置。')
        out=Path(d).resolve()/datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
        if j<4:
            cmd=[sys.executable,'-u','engine.py',['demo','vggt','photo','depth'][j],src,str(out),w,str(int(ba.get()))]
        else:
            cmd=[sys.executable,'-u','craft091.py']
            if j==4: cmd+=['--self-test','--example-dir',str(out)]
            else:
                cmd+=[src,str(out)]
                if j==5:
                    plan=filedialog.askopenfilename(title='CRAFT plan.json',filetypes=[('JSON','*.json')])
                    if not plan:return
                    cmd+=['--plan',plan]
                else:
                    if not messagebox.askyesno('在线 CRAFT','将向模型服务发送拟合照片或文本描述，可能产生 API 费用。继续吗？'):return
                    if j==6: cmd+=['--vision']
                    else:
                        from tkinter import simpledialog
                        desc=simpledialog.askstring('CRAFT','输入零件描述和尺寸（含单位）')
                        if not desc or not desc.strip():return
                        cmd+=['--text',desc]
        state.update(last=out,busy=True);go.config(state='disabled');progress.start();status.config(text='运行中')
        log.delete('1.0','end')
        threading.Thread(target=work,args=(cmd,out),daemon=True).start()
    def poll():
        while not q.empty():
            x=q.get()
            if type(x)==int:
                progress.stop();state['busy']=False;go.config(state='normal');status.config(text='流程结束，请看审核结果' if x==0 else '运行失败，请看日志')
            else:log.insert('end',x);log.see('end')
        root.after(100,poll)
    def show(p):
        if not p.exists():return messagebox.showinfo('提示','目录还未生成。')
        if os.name=='nt':os.startfile(str(p))
        else:subprocess.Popen(['open' if sys.platform=='darwin' else 'xdg-open',str(p)])
    go=ttk.Button(bar,text='▶  开始运行',command=start);go.pack(side='left')
    ttk.Button(bar,text='打开结果',command=lambda:show(state['last'] or Path(vals[2].get()))).pack(side='left',padx=8)
    ttk.Button(bar,text='使用说明',command=lambda:show(ROOT/('CRAFT说明.txt' if mode.current()>=4 else 'README.txt'))).pack(side='left')
    root.protocol('WM_DELETE_WINDOW',lambda:messagebox.showinfo('运行中','请等任务结束后关闭窗口。') if state['busy'] else root.destroy())
    poll();root.mainloop()
if __name__=='__main__':app()

