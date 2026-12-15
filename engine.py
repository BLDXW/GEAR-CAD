from pathlib import Path
import json,sys,subprocess
import numpy as np
from bridge43 import checked
from photo import demo
from run import main as core
from ba_demo import scene
from ba import refine
from rim import camera_in_cad

def launch(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)

def connect(folder,out,cache,ba):
    f=folder/'project.json'
    if not f.exists():
        print('已保存相对尺度观测。没有 project.json，无法确认毫米坐标和孔型，未生成 STEP。')
        return
    cfg=json.loads(f.read_text(encoding='utf-8-sig'))
    if cfg.get('trusted_calibration') is not True: raise ValueError('必须先独立验证坐标配准')
    with np.load(cache) as z, np.load(ba or cache) as poses:
        names=z['names'].tolist()
        views=[v for v in cfg['views'] if v['split']=='fit']
        if sorted(v['image'] for v in views)!=sorted(names): raise ValueError('拟合照片清单不一致')
        for v in views:
            i=names.index(v['image'])
            R,t=camera_in_cad(poses['R'][i],poses['t'][i],cfg['alignment'])
            v.update(K=z['K_original'][i].tolist(),R=R.tolist(),t=t.tolist())
    for v in cfg['views']:
        for k in ['image','mask']:
            if k in v:v[k]=str((folder/v[k]).resolve())
    file=out/'registered.json'
    file.write_text(json.dumps(cfg,indent=2))
    return check(file,out)

def check(file,out):
    r=checked(file,out/'cad')
    (out/'decision.json').write_text(json.dumps(r,indent=2))
    print('几何审核',r['status'],r.get('reason',''), '半径 mm',r.get('radius','未知'))
    if r['status']=='accept':print('已保存 cad/candidate.step，孔型沿用基准。')
    else: print('未提交新实体。')
    return r

def depth(file,out):
    from pipeline import View,process
    from eac import Node,dump
    from history import Versions
    cfg=json.loads(file.read_text(encoding='utf-8-sig'))
    w,l,h=cfg['stock_mm']
    base=(Node('plate','box',(('width',w),('length',l),('height',h))),)
    db=Versions(out/'versions.sqlite',base)
    try:
        for item in cfg['features']:
            def views(split):
                return [View(v['group'],np.load(file.parent/v['file'],allow_pickle=False),v['scale']) for v in item[split]]
            print(item['name'],process(db,item['name'],item['roi'],views('fit'),views('audit'),eps=cfg['eps']))
        if db.latest()[0]>1:
            db.export(out/'accepted_features.step')
            (out/'accepted_features.json').write_text(dump(db.current()))
    finally: db.db.close()

def execute(mode,src,out,weights,use_ba):
    out.mkdir(parents=True,exist_ok=False)
    print('输出目录',out)
    if mode=='demo':
        print('1/3  合成相机 BA 自检')
        r=refine(*scene(),sigma=.15)
        print('重投影误差 中位数/P90',r['before_px'],'→',r['after_px'])
        print('2/3  合成照片 → 孔口定位 → 独立复验')
        demo(out/'sample',True)
        r=check(out/'sample/scene.json',out)
        if r['status']!='accept':raise RuntimeError('示例未通过')
        print('3/3  独立深度示例 → 新增孔 → 冲突回退 → 重新提交')
        core(out/'core')
    elif mode=='photo':check(src,out)
    elif mode=='depth':depth(src,out)
    elif mode=='vggt':
        if not weights.is_file():raise ValueError('请选择 VGGT-1B 的 model.pt')
        print('VGGT 提取位姿、深度、置信度')
        launch('vggt_gei.py','--images',src,'--out',out,'--weights',weights)
        cache=out/'observations.npz'; b=None
        if use_ba:
            try:launch('ba.py',cache,'--out',out/'ba.npz')
            except subprocess.CalledProcessError:print('BA 未通过或运行异常，保留原始相机，请查看上方原因。')
            else:
                b=out/'ba.npz'
                launch('vggt_gei.py','--out',out,'--reuse','--ba',b)
        connect(src,out,cache,b)
    else:raise ValueError(mode)
if __name__=='__main__':
    m,f,o,w,b=sys.argv[1:]
    execute(m,Path(f).resolve(),Path(o).resolve(),Path(w),b=='1')
