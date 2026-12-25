from pathlib import Path
import argparse, json, os, subprocess, sys
from craft091 import check,read,convert,fixture
from correction10 import provider,settings
from astra10 import config as ai_config, profile as ai_profile
from solid09 import camera,png
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
import itertools
import hashlib
import datetime
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image,ImageOps

CORE=HERE
import refine09 as flow
from solid09 import mesh,build,render
import vggt_gei as vg


def mask_auto(rgb):
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float)
    rim=np.concatenate([lab[0],lab[-1],lab[:,0],lab[:,-1]])
    distance=np.linalg.norm(lab-np.median(rim,0),axis=-1)
    t=max(15,float(np.percentile(np.linalg.norm(rim-np.median(rim,0),axis=1),95))*1.5)
    m=(distance>t).astype('uint8')
    n,labels,stats,_=cv2.connectedComponentsWithStats(m)
    check(n>1,'No foreground; supply masks/')
    return labels==1+np.argmax(stats[1:,4])


def prepare(src,out):
    files=sorted(f for f in src.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.webp'} and f.is_file())
    check(4<=len(files)<=20,'Use 4 to 20 distinct photos in a dedicated folder')
    seen=set()
    views=[]
    for i,f in enumerate(files):
        with Image.open(f) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((480,480))
            rgb=np.asarray(im)
        digest=hashlib.sha256(rgb.tobytes()).digest()
        check(digest not in seen,'Repeated photo')
        seen.add(digest)
        manual=src/'masks'/(f.stem+'.png')
        if manual.exists():
            with Image.open(manual) as mm:
                check(abs(mm.width/mm.height-im.width/im.height)<.02,'Mask aspect ratio')
                mask=np.asarray(mm.convert('L').resize(im.size,Image.Resampling.NEAREST))>127
        else:
            mask=mask_auto(rgb)
        check(.02<mask.mean()<.9,'Unreliable mask for '+f.name)
        photo=out/f'view{i}.png'
        maskpath=out/f'mask{i}.png'
        im.save(photo)
        Image.fromarray(mask.astype('uint8')*255).save(maskpath)
        views.append(dict(group=str(i),image=str(photo),mask=str(maskpath),
                        split='audit' if i%4==3 else 'fit',width=im.width,height=im.height,size=list(mask.shape)))
    return views


def masks(v):
    return np.asarray(Image.open(v['mask']))>127


def poses(views,weights,out):
    fit=[v for v in views if v['split']=='fit']
    check(weights.is_file(),'Missing VGGT weights')
    def infer(items):
        rgb,boxes,A=vg.prepare([Path(v['image']) for v in items])
        K,E,D,C=vg.predict(rgb,weights,'auto')
        return np.linalg.solve(A,K),E,D,C,A
    K,E,D,C,A=infer(fit)
    clouds=[]
    for v,k,e,d,c,a in zip(fit,K,E,D,C,A):
        v.update(K=k.tolist(),R=e[:,:3].tolist(),t=e[:,3].tolist())
        m=cv2.warpAffine(masks(v).astype('uint8'),a[:2],(d.shape[1],d.shape[0]),flags=cv2.INTER_NEAREST)
        good=(m>0)&np.isfinite(d)&(d>0)&np.isfinite(c)&(c>0)
        check(good.sum()>100,'Insufficient depth support')
        y,x=np.where(good & (c>=np.median(c[good])))
        xyz=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(a@k).T*d[y,x,None]
        clouds.append((xyz-e[:,3])@e[:,:3])
    # Separate forward pass: audit observations never enter the fitted cloud.
    audits=[v for v in views if v['split']=='audit']
    kk,ee,*_=infer(fit+audits)
    def centers(es):return np.array([-e[:,:3].T@e[:,3] for e in es])
    target=centers(E)
    source=centers(ee[:len(fit)])
    u,_,vt=np.linalg.svd(np.mean([a[:,:3].T@b[:,:3] for a,b in zip(E,ee)],axis=0))
    r=u@vt
    check(np.linalg.det(r)>0,'Inconsistent anchor rotations')
    X=(source-source.mean(0))@r.T
    Y=target-target.mean(0)
    scale=(X*Y).sum()/max((X*X).sum(),1e-12)
    err=np.linalg.norm(scale*X-Y)/max(np.linalg.norm(Y),1e-12)
    check(scale>0 and err<.15 and np.linalg.norm(Y)>1e-5,'Camera anchor disagreement')
    b=target.mean(0)-scale*r@source.mean(0)
    for v,k,e in zip(audits,kk[len(fit):],ee[len(fit):]):
        R=e[:,:3]@r.T
        v.update(K=k.tolist(),R=R.tolist(),t=(scale*e[:,3]-R@b).tolist())
    flow.save(out/'camera_check.json',dict(relative_error=float(err)))
    return np.concatenate(clouds)


def surface(tris):
    rng=np.random.default_rng(13)
    a,b,c=tris.transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    return (tris[rng.choice(len(tris),6000,p=area/area.sum())]*rng.dirichlet([1]*3,6000)[:,:,None]).sum(1)


def align(points,p,fit):
    # World = s Q CAD + t. Use proper rotations only.
    tris=mesh(build(p))
    x=surface(tris)
    y=points[::max(1,len(points)//7000)]
    median=np.median(y,0)
    y=y[np.linalg.norm(y-median,axis=1)<=np.percentile(np.linalg.norm(y-median,axis=1),98)]
    check(len(y)>100,'Too few points')
    def axes(a):return np.linalg.eigh(np.cov(a.T))[1]
    u,v=axes(x),axes(y)
    s0=np.linalg.norm(np.std(y,axis=0))/np.linalg.norm(np.std(x,axis=0))
    check(s0>1e-8,'Degenerate scale')
    tree=cKDTree(y)
    pool=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            Q=(v[:,perm]*signs)@u.T
            if np.linalg.det(Q)<0:continue
            s=s0
            t=y.mean(0)-s*Q@x.mean(0)
            for _ in range(10):
                d,j=tree.query(s*x@Q.T+t)
                keep=d<=np.quantile(d,.8)
                a,b=x[keep],y[j[keep]]
                A,B=a-a.mean(0),b-b.mean(0)
                U,S,V=np.linalg.svd(B.T@A)
                U[:,-1]*=np.sign(np.linalg.det(U@V))
                Q=U@V
                s=float(np.clip(np.sum((A@Q.T)*B)/np.sum(A*A),.65*s0,1.45*s0))
                t=b.mean(0)-s*Q@a.mean(0)
            pool.append((float(np.median(tree.query(s*x@Q.T+t)[0])),s,Q,t))
    def camera(view,s,Q,t):
        R=np.asarray(view['R'])
        return dict(view,R=(R@Q).tolist(),t=((R@t+view['t'])/s).tolist())
    best=None
    for _,s,Q,t in sorted(pool,key=lambda a:a[0])[:6]:
        try:
            scores=[]
            for view in fit:
                mask=masks(view)
                pred=render(tris,camera(view,s,Q,t))>0
                scores.append(float((mask&pred).sum()/(mask|pred).sum()))
        except ValueError:continue
        quality=min(scores)
        if best is None or quality>best[0]:best=quality,s,Q,t
    check(best is not None and best[0]>=.55,'Low fit IoU; check masks, axes and initial geometry')
    quality,s,Q,t=best
    return lambda v:camera(v,s,Q,t),dict(min_fit_iou=quality,s=s,Q=Q.tolist(),t=t.tolist())

def defaults(p):
    steps={}
    for f in p[1:]:
        for key in ('r','w','l','h'):
            if key in f['p']:
                steps[f['id']+'.'+key]=f['p'][key]*.08
                if len(steps)>=8:return steps
    return steps


def initialize(args,src,out,fit):
    if args.craft:
        root=args.craft_root.resolve()/'pipeline'
        check((root/'app.py').is_file(),'CRAFT pipeline not found')
        job=out/'request.json'
        flow.save(job,dict(images=[v['image'] for v in fit]))
        dest=out/'native_plan.json'
        subprocess.run([args.craft_python,'-X','utf8',str(CORE/'craft091.py'),'_worker',str(root),str(job),str(dest)],check=True,timeout=int(os.getenv("GEAR_CRAFT_TIMEOUT","1800")))
        p=convert(json.loads(read(dest)))
    elif (src/'initial.json').exists():
        p=json.loads(read(src/'initial.json'))
    else:
        check((src/'plan.json').exists(),'Supply initial.json or plan.json, or explicitly enable --craft')
        p=convert(json.loads(read(src/'plan.json')))
    check(len(p)>0,'Empty CAD program')
    if args.width is not None:
        check(0<args.width<1e5 and p[0]['op']=='box','Width requires rectangular stock in mm')
        ratio=args.width/p[0]['p']['w']
        for f in p:
            for k in f['p']:f['p'][k]*=ratio
    build(p)
    flow.save(out/'initial.json',p)
    return p


def finish(scene,out,args):
    cfg=json.loads(read(scene))
    if 'initial' not in cfg:
        plan=scene.parent/'plan.json'
        initial=scene.parent/'initial.json'
        check(plan.exists() or initial.exists(),'Select registered.json or place plan.json or initial.json beside scene.json')
        cfg['initial']=json.loads(read(initial)) if initial.exists() else convert(json.loads(read(plan)))
    check('views' in cfg,'Missing views. Select a 0.9 registered scene, not a legacy plate scene.')
    for v in cfg['views']:
        for k in ('image','mask'):
            v[k]=str((scene.parent/v[k]).resolve())
    scene=out/'registered.json'
    flow.save(scene,cfg)
    mode=cfg.get('refinement_mode','legacy09')
    if getattr(args,'legacy_refine',False):mode='legacy09'
    if mode=='adaptive11':
        if args.live:raise ValueError('1.1 continuous host does not authorize structural AI; --legacy-refine --live uses the old mechanism')
        import refine11
        report=refine11.run(scene,out/'gear')
    elif mode=='legacy09':
        report=flow.run(scene,out/'gear',provider if args.live else None)
    else:raise ValueError('Unknown refinement_mode: '+str(mode))
    if report['errors']: raise RuntimeError('AI failed; inspect '+str(out/'gear/report.json'))
    print('Result:',report['status'],'; final fit score',report['final_score'])
    if report.get('reason'):print('Reason:',report['reason'])
    if report.get('audit_decision'):print('Audit:',report['audit_decision'])
    print(out/'gear'/'result.step')
    return report


def benchcad_scene(src,out,args):
    from evidence11 import FRONTS
    check(args.initial is not None and args.initial.is_file(),'Provide --initial path to a GEAR initial.json')
    check(not args.craft and not args.live and args.width is None and not args.legacy_refine,'BenchCAD mode reuses an existing initial CAD, no API or width override')
    photos=src/'photos' if (src/'photos').is_dir() else src
    views=prepare(photos,out)
    check(len(views)==4,'BenchCAD mode requires exactly four official views in order')
    for i,v in enumerate(views):
        check(v['width']==v['height']==256,'Use the official 256x256 BenchCAD views')
        v.update(projection='orthographic',front=FRONTS[i],parallel_scale=.55)
    p=json.loads(read(args.initial));build(p)
    scene=out/'benchcad_registered.json'
    flow.save(scene,dict(initial=p,views=views,camera_calibration='trusted',refinement_mode='adaptive11',benchmark_protocol='three fit official ortho views; one audit; normalized longest stock X gauge'))
    report=finish(scene,out,args)
    if args.benchcad_source:
        ref=src/'reference/truth.step';iou_path=args.benchcad_source/'benchcad_core/scoring/iou.py'
        check(ref.is_file() and iou_path.is_file(),'Missing evaluation STEP or official BenchCAD scorer')
        import importlib.util
        spec=importlib.util.spec_from_file_location('official_benchcad_iou',iou_path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        score=module.iou_step_vs_step;check(score(ref,ref)==1.,'Official scorer failed reference self-test')
        res=out/'gear/result.step';init=out/'gear/initial.step';check(score(res,res)==1. and score(init,init)==1.,'Official scorer failed CAD self-test')
        report['benchmark']=dict(protocol='normalized 64^3 IoU; no rotation alignment; reference opened after audit',initial_iou=score(init,ref),final_iou=score(res,ref))
        flow.save(out/'gear/report.json',report);print(json.dumps(report['benchmark'],indent=2))
    return report


def selftest(out,args):
    d=out/'input'
    d.mkdir()
    scene=d/'scene.json'
    truth=convert(fixture())
    truth[1]['p']['r']=4.
    tris=mesh(build(truth))
    views=[]
    for i,eye in enumerate([[50,-30,90],[-10,42,90],[26,55,82]]):
        v=camera(eye,[20,15,3])
        im=render(tris,v)
        v.update(image=f'{i}.png',mask=f'm{i}.png',group=str(i),split='audit' if i==2 else 'fit')
        (d/v['image']).write_bytes(png(im))
        (d/v['mask']).write_bytes(png((im>0).astype('uint8')*255))
        views.append(v)
    flow.save(d/'truth.json',truth)
    flow.save(scene,dict(initial=convert(fixture()),views=views,steps={'hole.r':1}))
    cfg=json.loads(read(scene))
    fit=[v for v in cfg['views'] if v['split']=='fit']
    for v in fit:
        v['mask']=str(scene.parent/v['mask'])
    true=json.loads(read(scene.parent/'truth.json'))
    cloud=surface(mesh(build(true)))
    Q=Rotation.from_rotvec([.1,.3,-.2]).as_matrix()
    scale=.04
    shift=np.array([.2,.5,.1])
    world=scale*cloud@Q.T+shift
    for v in fit:
        R=np.array(v['R'])@Q.T
        v.update(R=R.tolist(),t=(scale*np.array(v['t'])-R@shift).tolist())
    mapping,stats=align(world,true,fit)
    flow.save(out/'registration_test.json',stats)
    check(stats['min_fit_iou']>.75,'Registration self-test failed')
    check(mask_auto(np.pad(np.zeros((32,32,3),np.uint8),((10,10),(10,10),(0,0)),constant_values=255)).sum()==1024,'Mask test')
    check(convert(fixture())[1]['p']['z']==-2,'CRAFT coordinate test')
    report=finish(scene,out,args)
    check(report['status']=='accept','Demo failed')
    print('Offline checks passed. Real inference not tested.')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('source',type=Path,nargs='?')
    cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--version',action='version',version='GEAR-CAD 1.1.0-preview')
    cli.add_argument('--benchcad',action='store_true',help='Known orthographic BenchCAD pilot (no VGGT, no AI)')
    cli.add_argument('--initial',type=Path,help='Existing initial.json for --benchcad')
    cli.add_argument('--benchcad-source',type=Path,help='Optional official scorer repository, evaluation after model selection only')
    cli.add_argument('--legacy-refine',action='store_true',help='Explicit compatibility mode: original fixed-stock GEAR 1.0 refinement')
    cli.add_argument('--craft',action='store_true',help='Send fit photos to configured CRAFT service')
    cli.add_argument('--live',action='store_true',help='Send fit residuals to configured model on numeric stall')
    cli.add_argument('--width',type=float,help='Measured base box X width in mm')
    cli.add_argument('--weights',type=Path,default=ROOT/'weights/model.pt')
    cli.add_argument('--craft-root',type=Path,default=ROOT/'CRAFT-main')
    cli.add_argument('--craft-python',default=os.environ.get('CRAFT_PYTHON',sys.executable))
    cli.add_argument('--out',type=Path)
    cli.add_argument('--provider',choices=['kimi','openai'],help='Default kimi; can also set GEAR_PROVIDER')
    cli.add_argument('--model',help='Provider model ID; default selected provider flagship')
    if len(sys.argv)==1:
        import tkinter as tk
        from tkinter import filedialog,messagebox,simpledialog
        root=tk.Tk()
        root.withdraw()
        mode=simpledialog.askinteger("GEAR-CAD 1.1 preview",
            "1  离线自检（建议首次运行）\n2  已标定 0.9 工程\n3  照片 + 本地 plan.json 或 initial.json\n4  照片 + Kimi / Astra 初建\n5  旧版兼容：Kimi / Astra 初建及 AI 纠错\n输入模式编号",
            initialvalue=1,minvalue=1,maxvalue=5,parent=root)
        if mode is None:return
        if mode==1:sys.argv.append('--self-test')
        else:
            path=(filedialog.askopenfilename(parent=root,filetypes=[('Scene','*.json')]) if mode==2
                  else filedialog.askdirectory(parent=root,title='选择零件照片文件夹'))
            if not path:return
            sys.argv.append(path)
            if mode>=3:
                width=simpledialog.askfloat("尺度","矩形基体 X 方向实测宽度（毫米）。取消则沿用模型估计尺寸。",parent=root,minvalue=.0001)
                if width is not None:sys.argv.extend(['--width',str(width)])
            if mode>=4:
                if not messagebox.askyesno('确认联网','拟合照片将交给配置的 CRAFT 服务。模式 5 还会向纠错服务发送拟合图、预测图、参数和评分。可能产生 API 费用。继续？',parent=root):return
                sys.argv.append('--craft')
            if mode==5:sys.argv.extend(['--live','--legacy-refine'])
            if mode>=4:
                provider_name,model,_,keyvar=ai_profile()
                if not os.getenv(keyvar):
                    secret=simpledialog.askstring(model,keyvar+'（仅本次运行使用，取消退出）',show='*',parent=root)
                    if not secret or not secret.strip():return
                    os.environ[keyvar]=secret.strip()
                    del secret
        root.destroy()
    a=cli.parse_args()
    if a.provider:os.environ['GEAR_PROVIDER']=a.provider
    if a.model:os.environ['GEAR_PROVIDER_MODEL']=a.model
    if a.live and not a.legacy_refine:
        if a.benchcad:cli.error('--benchcad cannot use --live')
        print('Compatibility: --live uses legacy09 AI correction, not adaptive11.',flush=True);a.legacy_refine=True
    if a.craft:ai_config()
    if a.live:settings()

    out=(a.out or HERE/'results'/datetime.datetime.now().strftime('gear10_%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print('Output',out,flush=True)
    if a.craft or a.live:
        os.environ['GEAR_USAGE_LOG']=str(out/'api_usage.jsonl')
    if a.self_test:
        check(not a.craft and not a.live,'Self-test is offline')
        return selftest(out,a)
    check(a.source is not None,'Choose a photo folder or 0.9 scene.json')
    src=a.source.resolve()
    if a.benchcad:return benchcad_scene(src,out,a)
    if src.is_file():
        check(not a.craft and a.width is None,'Use a photo folder for CRAFT or width override')
        return finish(src,out,a)
    check(src.is_dir(),'Photo folder missing')
    views=prepare(src,out)
    fit=[v for v in views if v['split']=='fit']
    check(a.craft or (src/'initial.json').is_file() or (src/'plan.json').is_file(),'Missing initial.json or plan.json for offline mode')
    print('Estimating cameras and geometry',flush=True)
    cloud=poses(views,a.weights,out)
    print('Building initial solid',flush=True)
    p=initialize(a,src,out,fit)
    transform,stats=align(cloud,p,fit)
    stats.update(scale_source='measured stock width' if a.width else 'initial CAD dimensions; not independently measured',
                 craft_requested=a.craft,correction_enabled=a.live,craft_usage='api_usage.jsonl' if a.craft else 'disabled')
    flow.save(out/'alignment.json',stats)
    scene=out/'registered.json'
    cfg=dict(initial=p,views=[transform(v) for v in views])
    if a.legacy_refine:
        steps=json.loads(read(src/'steps.json')) if (src/'steps.json').exists() else defaults(p)
        fields={f['id']+'.'+key for f in p[1:] for key in f['p']}
        check(set(steps)<=fields,'Unknown or locked field in steps.json')
        cfg.update(refinement_mode='legacy09',locked=[p[0]['id']],steps=steps)
        if not steps:print('No editable dimensions, baseline export only. AI disabled.')
    else:
        cfg.update(refinement_mode='adaptive11',camera_calibration='estimated',camera_source='VGGT plus CAD registration')
        if (src/'steps.json').exists():
            steps=json.loads(read(src/'steps.json'));check(isinstance(steps,dict),'steps.json must be a mapping');cfg['editable_fields']=list(steps)
        if (src/'locked_fields.json').exists():
            locked=json.loads(read(src/'locked_fields.json'));check(isinstance(locked,list) and all(isinstance(x,str) for x in locked),'locked_fields.json must be a list');cfg['locked_fields']=locked
    flow.save(scene,cfg)
    print('Searching and auditing',flush=True)
    return finish(scene,out,a)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('GEAR-CAD:',type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
