# Resolve the release before importing any version-specific modules.
if __name__ == "__main__":
    import os, sys
    from pathlib import Path
    release = os.environ.get("GEAR_VERSION", "1.5.0")
    if release in ("1.4.2", "1.3.2"):
        script = Path(__file__).resolve().parents[1] / ("baseline142" if release == "1.4.2" else "baseline132") / Path(__file__).name
        os.execv(sys.executable, [sys.executable, "-X", "utf8", str(script), *sys.argv[1:]])
    if release != "1.5.0":
        raise SystemExit("GEAR_VERSION must be 1.5.0, 1.4.2 or 1.3.2")

from pathlib import Path
import argparse, json, os, subprocess, sys
from craft091 import check,read,convert,fixture
from correction10 import settings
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
def save(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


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
    check(4<=len(files)<=64,'Use 4 to 64 distinct photos in a dedicated folder')
    n=len(files)
    # Preserve the official four-view split. For dense sets, reserve 4–8
    # evenly spaced held-out frames before any fit-only inference/selection.
    audit_ids=set(range(3,n,4)) if n<12 else set(np.linspace(1,n-2,min(8,max(4,n//8)),dtype=int))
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
                        split='audit' if i in audit_ids else 'fit',width=im.width,height=im.height,size=list(mask.shape)))
    return views


def masks(v):
    return np.asarray(Image.open(v['mask']))>127


@vg.inference_session()
def poses(views,weights,out,save_depth=True,batch_size=16):
    """Fit-only geometry, with registered overlapping batches for long sets.
    Audit registration never alters fitted camera/point/depth estimates.
    All batches must pass gauge consistency checks; no silent omitted views.
    """
    fit=[v for v in views if v['split']=='fit']
    audits=[v for v in views if v['split']=='audit']
    check(weights.is_file(),'Missing VGGT weights')
    check(8<=batch_size<=64,'VGGT batch size must be 8..64')
    checks=[]
    def infer(items):
        rgb,boxes,A=vg.prepare([Path(v['image']) for v in items])
        K,E,D,C=vg.predict(rgb,weights,'auto')
        return np.linalg.solve(A,K),E,D,C,A
    def centers(es):return np.array([-e[:,:3].T@e[:,3] for e in es])
    def gauge(target,source):
        u,_,vt=np.linalg.svd(np.mean([a[:,:3].T@b[:,:3] for a,b in zip(target,source)],axis=0))
        r=u@vt
        check(np.linalg.det(r)>0,'Inconsistent anchor rotations')
        x,y=centers(source),centers(target)
        X=(x-x.mean(0))@r.T;Y=y-y.mean(0)
        scale=(X*Y).sum()/max((X*X).sum(),1e-12)
        err=np.linalg.norm(scale*X-Y)/max(np.linalg.norm(Y),1e-12)
        angle=np.max([Rotation.from_matrix(a[:,:3]@(b[:,:3]@r.T).T).magnitude() for a,b in zip(target,source)])
        check(scale>0 and err<.15 and np.linalg.norm(Y)>1e-5 and angle<np.deg2rad(12),'Camera anchor disagreement')
        return float(scale),r,y.mean(0)-scale*r@x.mean(0),float(err),float(np.rad2deg(angle))
    def change(e,s,r,b):
        R=e[:,:3]@r.T
        return np.column_stack((R,s*e[:,3]-R@b))
    clouds=[];cams={}
    def add(v,k,e,d,c,a,s=1.):
        v.update(K=k.tolist(),R=e[:,:3].tolist(),t=e[:,3].tolist())
        cams[id(v)]=e
        m=cv2.warpAffine(masks(v).astype('uint8'),a[:2],(d.shape[1],d.shape[0]),flags=cv2.INTER_NEAREST)
        good=(m>0)&np.isfinite(d)&(d>0)&np.isfinite(c)&(c>0)
        check(good.sum()>100,'Insufficient depth support')
        v['confidence']=float(np.clip(good.sum()/max(1,(m>0).sum()),.15,1.))
        if save_depth:
            w,h=int(v['width']),int(v['height'])
            depth_original=cv2.warpAffine(np.where(good,d*s,0).astype(np.float32),a[:2],(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
            confidence_original=cv2.warpAffine(np.where(good,c,0).astype(np.float32),a[:2],(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
            dp=out/f'depth_fit_{v["group"]}.npz'
            np.savez_compressed(dp,depth=depth_original,confidence=confidence_original)
            v.update(depth_npz=str(dp),depth_source='estimated_vggt',depth_scale=1.)
        y,x=np.where(good & (c>=np.median(c[good])))
        if len(y)>4096:
            pick=np.linspace(0,len(y)-1,4096,dtype=int);y,x=y[pick],x[pick]
        xyz=np.column_stack((x,y,np.ones(len(x))))@np.linalg.inv(a@k).T*d[y,x,None]*s
        clouds.append((xyz-e[:,3])@e[:,:3])
    seed_indices=list(range(len(fit))) if len(fit)<=batch_size else np.linspace(0,len(fit)-1,batch_size,dtype=int).tolist()
    seed=[fit[i] for i in seed_indices]
    K,E,D,C,A=infer(seed)
    for v,k,e,d,c,a in zip(seed,K,E,D,C,A):add(v,k,e,d,c,a)
    # Fixed fit-only anchors spaced over the initial estimated camera centres.
    # Farthest-point selection improves baseline conditioning.
    centers0=centers(E);aid=[int(np.argmax(np.linalg.norm(centers0-centers0.mean(0),axis=1)))]
    while len(aid)<min(4,len(seed)):
        dist=np.min(np.linalg.norm(centers0[:,None]-centers0[aid][None,:],axis=2),axis=1)
        dist[aid]=-1;aid.append(int(np.argmax(dist)))
    anchors=[seed[i] for i in sorted(aid)]
    anchor_e=np.array([cams[id(v)] for v in anchors])
    rest=[v for i,v in enumerate(fit) if i not in seed_indices]
    capacity=batch_size-len(anchors)
    for start in range(0,len(rest),capacity):
        part=rest[start:start+capacity]
        kk,ee,dd,cc,aa=infer(anchors+part);n=len(anchors)
        s,r,b,err,angle=gauge(anchor_e,ee[:n])
        checks.append(dict(stage='fit_batch',count=len(part),relative_error=err,rotation_error_deg=angle))
        for v,k,e,d,c,a in zip(part,kk[n:],ee[n:],dd[n:],cc[n:],aa[n:]):add(v,k,change(e,s,r,b),d,c,a,s)
    if len(fit)+len(audits)<=batch_size:
        # Preserve the old small-set calibration path.
        audit_anchors=fit;audit_e=np.array([cams[id(v)] for v in fit])
    else:audit_anchors=anchors;audit_e=anchor_e
    capacity=batch_size-len(audit_anchors)
    if audits and capacity<=0:raise ValueError('No audit batch capacity')
    for start in range(0,len(audits),max(1,capacity)):
        part=audits[start:start+capacity];n=len(audit_anchors)
        kk,ee,*_=infer(audit_anchors+part)
        s,r,b,err,angle=gauge(audit_e,ee[:n])
        checks.append(dict(stage='audit_registration',count=len(part),relative_error=err,rotation_error_deg=angle))
        for v,k,e in zip(part,kk[n:],ee[n:]):
            e=change(e,s,r,b);v.update(K=k.tolist(),R=e[:,:3].tolist(),t=e[:,3].tolist())
    save(out/'camera_check.json',dict(relative_error=max([c['relative_error'] for c in checks],default=0.),batch_size=batch_size,
              fit_views=len(fit),audit_views=len(audits),registered_fit_views=len(cams),batches=checks))
    return np.concatenate(clouds)


def surface(tris):
    rng=np.random.default_rng(13)
    a,b,c=tris.transpose(1,0,2)
    area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    return (tris[rng.choice(len(tris),6000,p=area/area.sum())]*rng.dirichlet([1]*3,6000)[:,:,None]).sum(1)


def align(points,p,fit,triangles=None):
    # World = s Q CAD + t. Use proper rotations only.
    tris=mesh(build(p)) if triangles is None else triangles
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
        cam=dict(view,R=(R@Q).tolist(),t=((R@t+view['t'])/s).tolist())
        if 'depth_npz' in view:cam['depth_scale']=float(view.get('depth_scale',1.))/float(s)
        return cam
    best=None
    fit_masks=[masks(v) for v in fit]
    for _,s,Q,t in sorted(pool,key=lambda a:a[0])[:6]:
        try:
            scores=[]
            for view,mask in zip(fit,fit_masks):
                cam=camera(view,s,Q,t)
                if triangles is not None:
                    from direct12 import render_evidence
                    cam.update(size=(mask.shape[0],mask.shape[1]),projection='pinhole')
                    pred=render_evidence(np.asarray(tris),cam)[0]>0
                else:pred=render(tris,cam)>0
                scores.append(float((mask&pred).sum()/(mask|pred).sum()))
        except ValueError:continue
        quality=min(scores)
        if best is None or quality>best[0]:best=quality,s,Q,t
    check(best is not None and best[0]>=.55,'Low fit IoU; check masks, axes and initial geometry')
    quality,s,Q,t=best
    return lambda v:camera(v,s,Q,t),dict(min_fit_iou=quality,s=s,Q=Q.tolist(),t=t.tolist())

def read_registered(scene):
    cfg=json.loads(read(scene))
    check('views' in cfg,'Missing views in registered scene')
    for v in cfg['views']:
        for k in ('image','mask','depth_npz'):
            if k in v:v[k]=str((scene.parent/v[k]).resolve())
    return cfg

def refinement_mode(cfg,args):
    """Old serialized mode labels are data provenance, not authorization.
    Historical engines remain explicit command-line comparisons only.
    """
    previous=cfg.get('refinement_mode','native13')
    check(previous in ('native13','adaptive11','legacy09'),'Unknown refinement_mode: '+str(previous))
    mode='native13'
    if getattr(args,'adaptive11',False):mode='adaptive11'
    if getattr(args,'legacy_refine',False):mode='legacy09'
    if getattr(args,'analysis_only',False):mode='native13'
    if previous!=mode:cfg['source_refinement_mode']=previous
    cfg['refinement_mode']=mode
    return mode


def initialize(args,src,out,fit,*,with_shape=False):
    if args.craft:
        root=args.craft_root.resolve()/'pipeline'
        check((root/'app.py').is_file(),'CRAFT pipeline not found')
        job=out/'request.json'
        from view_selection import select_views
        selected,selection=select_views(fit,maximum=getattr(args,'ai_max_views',8))
        save(out/'view_selection.json',selection)
        save(job,dict(images=[v['image'] for v in selected]))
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
    shape=build(p)
    save(out/'initial.json',p)
    return (p,shape) if with_shape else p


def finish(scene,out,args,shape=None,*,destination=None):
    cfg=json.loads(read(scene))
    if 'initial' not in cfg:
        plan=scene.parent/'plan.json'
        initial=scene.parent/'initial.json'
        check(plan.exists() or initial.exists(),'Select registered.json or place plan.json or initial.json beside scene.json')
        cfg['initial']=json.loads(read(initial)) if initial.exists() else convert(json.loads(read(plan)))
    cfg.setdefault('views',[])
    for v in cfg['views']:
        for k in ('image','mask','depth_npz'):
            if k in v:v[k]=str((scene.parent/v[k]).resolve())
    cfg['refinement_mode']='native13'
    scene=out/'registered.json'
    save(scene,cfg)
    import direct12
    import cadquery as cq
    from analysis13 import legacy_plan_source
    p=cfg['initial'];ip=out/'legacy_initial.step'
    if shape is None:shape=build(p)
    codepath=None;mapping={};prepared=None
    try:
        code,mapping,model=legacy_plan_source(p,shape=shape,return_model=True)
        codepath=out/'legacy_parameterized.py';codepath.write_text(code,encoding='utf-8')
        prepared=(model,dict(status='source_parameterized',attempts=[dict(stage='certified_plan',parameter_count=len(model.fields))]))
        ip=None
    except Exception as exc:
        cq.exporters.export(shape,str(ip))
        print('Plan replay unavailable, analyzing original STEP:',type(exc).__name__)
    locked=list(cfg.get('locked_fields',[]))
    for f in cfg.get('locked',[]):locked.extend(k for k in mapping if k.startswith(f+'.'))
    editable=cfg.get('editable_fields')
    if editable is None and 'steps' in cfg:editable=list(cfg['steps'])
    def mapped(fields):
        out=[]
        for k in fields:
            v=mapping.get(k,k);out.extend(v if isinstance(v,list) else [v])
        return out
    locked=mapped(locked);editable=None if editable is None else mapped(editable)
    return direct12.run(codepath,cfg['views'],destination or out/'gear',trusted=cfg.get('camera_calibration')=='trusted',initial_step=ip,prepared=prepared,
                        numeric=not getattr(args,'no_numeric',False),pose=not getattr(args,'no_pose',False),locked_fields=locked,editable_fields=editable,analysis_only=getattr(args,'analysis_only',False),max_seconds=getattr(args,'refine_seconds',180),structural_ai=getattr(args,'structural_ai',False),structural_candidate=getattr(args,'structural_candidate',None))

def benchcad_scene(src,out,args):
    from view_geometry import FRONTS
    check(args.initial is not None and args.initial.is_file(),'Provide --initial path to a GEAR initial.json')
    check(not args.craft and args.width is None,'BenchCAD mode reuses an existing initial CAD, no API or width override')
    photos=src/'photos' if (src/'photos').is_dir() else src
    views=prepare(photos,out)
    check(len(views)==4,'BenchCAD mode requires exactly four official views in order')
    for i,v in enumerate(views):
        check(v['width']==v['height']==256,'Use the official 256x256 BenchCAD views')
        v.update(projection='orthographic',front=FRONTS[i],parallel_scale=.55)
    p=json.loads(read(args.initial))
    scene=out/'benchcad_registered.json'
    save(scene,dict(initial=p,views=views,camera_calibration='trusted',refinement_mode='native13',benchmark_protocol='three fit official ortho views; one audit; normalized longest stock X gauge'))
    report=finish(scene,out,args)
    return benchcad_evaluate(src,out,args,report)


def verified_scorer(path):
    # Never import Python from a dataset or caller-supplied source directory.
    from benchcad_core.scoring.iou import iou_step_vs_step
    local=HERE/'benchcad_core/scoring/iou.py'
    if Path(path).read_bytes().replace(b'\r\n',b'\n')!=local.read_bytes().replace(b'\r\n',b'\n'):
        raise ValueError('Scorer differs from bundled implementation')
    return iou_step_vs_step


def benchcad_evaluate(src,out,args,report):
    if args.benchcad_source:
        ref=src/'reference/truth.step';iou_path=args.benchcad_source/'benchcad_core/scoring/iou.py'
        check(ref.is_file() and iou_path.is_file(),'Missing evaluation STEP or official BenchCAD scorer')
        score=verified_scorer(iou_path)
        check(score(ref,ref)==1.,'Official scorer failed reference self-test')
        res=out/'gear/result.step';init=out/'gear/initial.step';check(score(res,res)==1. and score(init,init)==1.,'Official scorer failed CAD self-test')
        report['benchmark']=dict(protocol='normalized 64^3 IoU; no rotation alignment; reference opened after audit',initial_iou=score(init,ref),final_iou=score(res,ref))
        save(out/'gear/report.json',report);print(json.dumps(report['benchmark'],indent=2))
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
    save(d/'truth.json',truth)
    save(scene,dict(initial=convert(fixture()),views=views,steps={'hole.r':1},refinement_mode='native13'))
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
    save(out/'registration_test.json',stats)
    check(stats['min_fit_iou']>.75,'Registration self-test failed')
    check(mask_auto(np.pad(np.zeros((32,32,3),np.uint8),((10,10),(10,10),(0,0)),constant_values=255)).sum()==1024,'Mask test')
    check(convert(fixture())[1]['p']['z']==-2,'CRAFT coordinate test')
    report=finish(scene,out,args)
    check(report['status']=='accept','Demo failed')
    print('Offline checks passed. Real inference not tested.')


def generation_views(views):
    # With only four photographs, one is held out from the numerical solver
    # but shared with initial generation, as in the frozen Batch protocol.
    # Do not mutate the original role assignments.
    if len(views)==4 and sum(v.get('split')=='fit' for v in views)==3:
        return [dict(v,split='fit',generation_shared=v['split']=='audit') for v in views]
    if sum(v.get('split')=='fit' for v in views)<4:
        raise ValueError('Direct generation needs four usable views')
    return views

def main(argv=None):
    args=sys.argv[1:] if argv is None else argv
    if args and args[0]=='batch':
        from batch_generation import main as batch_main
        return batch_main(args[1:])
    cli=argparse.ArgumentParser(epilog='Use gear10.py batch --help for offline generation plans and resume.')
    cli.add_argument('source',type=Path,nargs='?')
    cli.add_argument('--self-test',action='store_true')
    cli.add_argument('--version',action='version',version='GEAR-CAD 1.5.0')
    cli.add_argument('--benchcad',action='store_true',help='Known orthographic BenchCAD cameras, offline by default')
    cli.add_argument('--initial',type=Path,help='Existing initial.json for --benchcad')
    cli.add_argument('--benchcad-source',type=Path,help='Optional official scorer repository, evaluation after model selection only')
    cli.add_argument('--refine-seconds',type=float,default=180,help='Cooperative numeric search budget per model, not a kernel-call kill timeout')
    cli.add_argument('--no-numeric',action='store_true',help='Disable dimension solving for ablation')
    cli.add_argument('--no-pose',action='store_true',help='Freeze registered pose for ablation')
    cli.add_argument('--analysis-only',action='store_true',help='Always report geometry, do not modify shape')
    cli.add_argument('--initial-step',type=Path,help='Existing valid STEP: analyze then infer exact parameters if possible')
    cli.add_argument('--craft',action='store_true',help='Optional legacy CRAFT initialization; off by default')
    cli.add_argument('--select-views-only',action='store_true',help='Offline diagnostic: select AI images without calling AI or modifying CAD')
    cli.add_argument('--ai-max-views',type=int,choices=range(4,9),default=8,help='Maximum fit images for direct AI generation; all fit images remain in refinement')
    cli.add_argument('--vggt-batch-size',type=int,choices=range(8,65),default=16,help='Maximum camera inference views per registered batch')
    cli.add_argument('--execution-repair-ai',action='store_true')
    cli.add_argument('--direct',action='store_true',help='Explicitly authorize one direct CadQuery generation call')
    cli.add_argument('--cadquery',type=Path,help='Offline CadQuery source, use new native parameter host')
    cli.add_argument('--structural-ai',action='store_true',help='Explicitly authorize at most one additional localized AI edit request after numeric evidence routing')
    cli.add_argument('--structural-candidate',type=Path,help='Optional offline candidate; only considered when deterministic routing permits')
    cli.add_argument('--craft-plan',type=Path,help='Optional cached CRAFT IR, compile to generic CadQuery without paid API')
    cli.add_argument('--width',type=float,help='Measured base box X width in mm')
    cli.add_argument('--weights',type=Path,default=ROOT/'weights/model.pt')
    cli.add_argument('--craft-root',type=Path,default=ROOT/'CRAFT-main')
    cli.add_argument('--craft-python',default=os.environ.get('CRAFT_PYTHON',sys.executable))
    cli.add_argument('--out',type=Path)
    cli.add_argument('--provider',choices=['kimi','openai'],help='Default kimi; can also set GEAR_PROVIDER')
    cli.add_argument('--model',help='Provider model ID; default selected provider flagship')
    if argv is None and len(sys.argv)==1:
        import tkinter as tk
        from tkinter import filedialog,messagebox,simpledialog
        root=tk.Tk()
        root.withdraw()
        mode=simpledialog.askinteger("GEAR-CAD 1.5.0 research preview",
            "1  离线自检（建议首次运行）\n2  已标定 工程\n3  照片 + 本地 plan.json 或 initial.json\n4  照片 + Kimi 直接 CadQuery 初建\n5  可选 CRAFT 初建\n输入模式编号",
            initialvalue=1,minvalue=1,maxvalue=5,parent=root)
        if mode is None:return
        if mode==1:sys.argv.append('--self-test')
        else:
            path=(filedialog.askopenfilename(parent=root,filetypes=[('Scene','*.json')]) if mode==2
                  else filedialog.askdirectory(parent=root,title='选择零件照片文件夹'))
            if not path:return
            sys.argv.append(path)
            if mode in (3,5):
                width=simpledialog.askfloat("尺度","矩形基体 X 方向实测宽度（毫米）。取消则沿用模型估计尺寸。",parent=root,minvalue=.0001)
                if width is not None:sys.argv.extend(['--width',str(width)])
            if mode>=4:
                if not messagebox.askyesno('确认联网','拟合照片将交给配置的 AI 服务。模式4为直接CadQuery，模式5使用CRAFT初建。可能产生API费用。继续？',parent=root):return
                sys.argv.append('--direct' if mode==4 else '--craft')
                if messagebox.askyesno('可选AI结构纠错','只在数值算法不能解释局部多视角残差时，允许额外1次AI结构纠错请求？',default='no',parent=root):sys.argv.append('--structural-ai')
            if mode>=4:
                provider_name,model,_,keyvar=ai_profile()
                if not os.getenv(keyvar):
                    secret=simpledialog.askstring(model,keyvar+'（仅本次运行使用，取消退出）',show='*',parent=root)
                    if not secret or not secret.strip():return
                    os.environ[keyvar]=secret.strip()
                    del secret
        root.destroy()
    cli.add_argument('--legacy-refine','--adaptive11',action='store_true',dest='old_mode',help=argparse.SUPPRESS)
    cli.add_argument('--live',action='store_true',help=argparse.SUPPRESS)
    a=cli.parse_args(argv)
    if a.select_views_only and any([a.direct,a.craft,a.cadquery,a.craft_plan,a.initial_step,a.live,a.structural_ai,a.structural_candidate,a.self_test]):cli.error('Selection-only is an offline view diagnostic; do not request CAD generation/refinement')
    if a.execution_repair_ai and not a.direct:cli.error('repair requires --direct')
    if a.old_mode or a.live:
        print('Compatibility flags use 1.5.0. Extra AI requires --structural-ai.',file=sys.stderr)
    if not 1<=a.refine_seconds<=3600:cli.error('--refine-seconds must be in [1,3600]')
    if (a.direct or a.cadquery or a.craft_plan or a.initial_step) and (a.craft or a.width is not None):cli.error('Direct native host cannot use CRAFT, legacy AI correction, or box-only width override')
    if sum(bool(x) for x in (a.direct,a.cadquery,a.craft_plan))>1:cli.error('Choose exactly one direct initialization source')
    if a.analysis_only and (a.direct or a.craft or a.structural_ai):cli.error('analysis-only requires an existing model; no paid or legacy edit mode')
    if a.provider:os.environ['GEAR_PROVIDER']=a.provider
    if a.model:os.environ['GEAR_PROVIDER_MODEL']=a.model
    if a.benchcad and a.craft:cli.error('Use --craft-plan for a cached BenchCAD plan or --direct for authorized generation')
    if a.benchcad and a.initial and (a.cadquery or a.initial_step or a.craft_plan or a.direct):cli.error('Conflicting BenchCAD initial inputs')
    if a.craft or a.direct:ai_config()
    if a.structural_ai:settings()

    out=(a.out or HERE/'results'/datetime.datetime.now().strftime('gear10_%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    print('Output',out,flush=True)
    if a.craft or a.direct or a.structural_ai:
        os.environ['GEAR_USAGE_LOG']=str(out/'api_usage.jsonl')
    if a.self_test:
        check(not a.craft and not a.direct and not a.structural_ai,'Self-test is offline')
        return selftest(out,a)
    check(a.source is not None,'Choose a photo folder or registered scene.json')
    src=a.source.resolve()
    try:
        return dispatch(src,out,a)
    except Exception as exc:
        # A failed camera or image stage cannot authorize an edit. Still
        # inspect any available local solid and preserve the original STEP.
        if (out/'gear').exists() or not src.is_dir() or (a.direct and not (out/'initial.py').exists()):raise
        import direct12
        source=next((f for f in (out/'initial.py',a.cadquery,src/'initial.py')
                     if f and f.is_file() and (f!=src/'initial.py' or not (a.initial_step or a.initial or a.craft or a.direct))),None)
        if source or a.initial_step:
            report=direct12.run(source,[],out/'gear',initial_step=a.initial_step,analysis_only=True)
        else:
            plan=next((f for f in (out/'initial.json',a.initial,src/'initial.json',src/'plan.json')
                       if f and f.is_file() and (f.parent!=src or not (a.craft or a.direct))),None)
            if not plan:raise
            initial=json.loads(read(plan))
            if plan.name=='plan.json':initial=convert(initial)
            scene=out/'unregistered.json'
            save(scene,dict(initial=initial,views=[]))
            report=finish(scene,out,argparse.Namespace(analysis_only=True))
        report['input_failure']=type(exc).__name__+': '+str(exc)[:180]
        save(out/'gear/report.json',report)
        print('Analysis only, initial shape retained:',report['input_failure'],file=sys.stderr)
        return report


def dispatch(src,out,a):
    if a.select_views_only:
        from view_selection import select_views
        if src.is_file():
            cfg=read_registered(src);views=cfg['views']
        else:
            photos=src/'photos' if a.benchcad and (src/'photos').is_dir() else src
            views=prepare(photos,out)
            if a.benchcad:
                from view_geometry import FRONTS
                check(len(views)==4,'BenchCAD requires four official views')
                for v,front in zip(views,FRONTS):v.update(projection='orthographic',front=front,parallel_scale=.55)
            else:poses(views,a.weights,out,batch_size=a.vggt_batch_size)
        pool=generation_views(views)
        chosen,selection=select_views(pool,maximum=a.ai_max_views)
        selection['audit_visible_to_ai']=any(v.get('generation_shared',False) for v in chosen)
        save(out/'view_selection.json',selection)
        print('Selected fit groups:',selection['selected_groups'])
        return selection

    # Generator-independent native host. A cached source always takes the
    # offline path; a paid request is never inferred from missing files.
    if a.cadquery or a.craft_plan or a.initial_step or a.direct or (src.is_dir() and (src/'initial.py').is_file() and not a.craft and not a.initial):
        import direct12
        if a.craft_plan:
            from craft_native12 import to_cadquery
            a.cadquery=out/'craft_initial.py'
            ir=read(a.craft_plan);(out/'native_plan.json').write_text(ir,encoding='utf-8')
            try:a.cadquery.write_text(to_cadquery(json.loads(ir)),encoding='utf-8')
            except Exception as exc:
                save(out/'craft_conversion_report.json',dict(status='unsupported',reason=type(exc).__name__+': '+str(exc)[:180]))
                if not a.initial_step:raise
                a.cadquery=None
        if src.is_file():
            check(not a.benchcad,'Registered observations are not official four-view BenchCAD mode')
            cfg=read_registered(src);views=cfg['views']
            source=a.cadquery
            if a.direct:
                check(cfg.get('camera_calibration')=='trusted' and all(v.get('projection')=='orthographic' for v in views),
                      'Direct generation from registered scenes requires trusted orthographic cameras; use the photo folder for pinhole registration')
                source=direct12.generate(generation_views(views),out/'initial.py',execution_repair=a.execution_repair_ai,max_views=a.ai_max_views)
            return direct12.run(source,views,out/'gear',trusted=cfg.get('camera_calibration')=='trusted',structural_candidate=a.structural_candidate,initial_step=a.initial_step,analysis_only=a.analysis_only,locked_fields=cfg.get('locked_fields'),editable_fields=cfg.get('editable_fields'),numeric=not a.no_numeric,pose=not a.no_pose,max_seconds=a.refine_seconds,structural_ai=a.structural_ai)
        photos=src/'photos' if a.benchcad and (src/'photos').is_dir() else src
        views=prepare(photos,out)
        fit=[v for v in views if v['split']=='fit']
        if a.benchcad:
            from view_geometry import FRONTS
            check(len(views)==4,'BenchCAD requires four views')
            for i,v in enumerate(views):v.update(projection='orthographic',front=FRONTS[i],parallel_scale=.55)
        evidence=None
        if not a.benchcad:
            cloud=poses(views,a.weights,out,batch_size=a.vggt_batch_size)
            # Fit-only point cloud summary, relative gauge. Registration uses
            # full fit cloud. Four-photo generation shares one image, logged below.
            lo,hi=np.quantile(cloud,[.02,.98],axis=0);scale=max(float((hi-lo).max()),1e-10)
            evidence={'center':((lo+hi)/2).tolist(),'size':scale,
                      'world_extent_ratios':((hi-lo)/scale).tolist(),
                      'principal_extent_ratios':(lambda x:(x/max(float(x.max()),1e-10)).tolist())(np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(cloud.T)),0))),
                      'confidence_note':'VGGT fit support fraction; heuristic not calibrated covariance'}
        source=direct12.generate(generation_views(views),out/'initial.py',geometry_evidence=evidence,execution_repair=a.execution_repair_ai,max_views=a.ai_max_views) if a.direct else (a.cadquery or (src/'initial.py' if (src/'initial.py').exists() and not a.initial_step else None))
        if not a.benchcad:
            from analysis13 import admit
            prepared=admit(step=a.initial_step,source=Path(source).read_text(encoding='utf-8') if source else None)
            mapping,stats=align(cloud,None,fit,triangles=direct12.mesh(prepared[0].initial))
            save(out/'alignment.json',stats);views=[mapping(v) for v in views]
        report=direct12.run(source,views,out/'gear',prepared=None if a.benchcad else prepared,trusted=a.benchcad,structural_candidate=a.structural_candidate,initial_step=a.initial_step,analysis_only=a.analysis_only,numeric=not a.no_numeric,pose=not a.no_pose,max_seconds=a.refine_seconds,structural_ai=a.structural_ai)
        return benchcad_evaluate(src,out,a,report) if a.benchcad else report
    if a.benchcad:return benchcad_scene(src,out,a)
    if src.is_file():
        check(not a.craft and a.width is None,'Use a photo folder for CRAFT or width override')
        return finish(src,out,a)
    check(src.is_dir(),'Photo folder missing')
    views=prepare(src,out)
    fit=[v for v in views if v['split']=='fit']
    check(a.craft or (src/'initial.json').is_file() or (src/'plan.json').is_file(),'Missing initial.json or plan.json for offline mode')
    print('Estimating cameras and geometry',flush=True)
    cloud=poses(views,a.weights,out,batch_size=a.vggt_batch_size)
    print('Building initial solid',flush=True)
    p,shape=initialize(a,src,out,fit,with_shape=True)
    from direct12 import mesh as native_mesh
    transform,stats=align(cloud,p,fit,triangles=native_mesh(shape))
    stats.update(scale_source='measured stock width' if a.width else 'initial CAD dimensions; not independently measured',
                 craft_requested=a.craft,correction_enabled=a.structural_ai,craft_usage='api_usage.jsonl' if a.craft else 'disabled')
    save(out/'alignment.json',stats)
    scene=out/'registered.json'
    cfg=dict(initial=p,views=[transform(v) for v in views])
    cfg.update(refinement_mode='native13',camera_calibration='estimated',camera_source='VGGT plus CAD registration')
    if (src/'steps.json').exists():
        steps=json.loads(read(src/'steps.json'));check(isinstance(steps,dict),'steps.json must be a mapping');cfg['editable_fields']=list(steps)
    if (src/'locked_fields.json').exists():
        locked=json.loads(read(src/'locked_fields.json'));check(isinstance(locked,list) and all(isinstance(x,str) for x in locked),'locked_fields.json must be a list');cfg['locked_fields']=locked
    save(scene,cfg)
    print('Searching and auditing',flush=True)
    return finish(scene,out,a,shape)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print('GEAR-CAD:',type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
