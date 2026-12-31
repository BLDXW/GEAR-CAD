"""Offline workers. Only render and score are given a reference path."""
import sys,time,json,hashlib,shutil
from pathlib import Path as P
def offline(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
        raise PermissionError('offline GEAR experiment')
sys.addaudithook(offline)
role,main,root,out,*args=sys.argv[1:]
sys.path.insert(0,main)
import numpy as np
import cv2
cv2.setNumThreads(1)
import direct12 as d,gear10
from analysis13 import admit
from design import design,render,check,diagnostics,probes,AUDIT
from trace_pair import Trace
root,out=P(root),P(out)
read=lambda p:json.loads(p.read_bytes())
def put(name,x):
    (out/name).write_text(json.dumps(x,allow_nan=False,indent=1),encoding='utf8')
source=root/'seed/source.txt'
seed=root/'seed/initial.step'
def host():
    return admit(step=seed,source=source.read_text(encoding='utf8'))
def scene(group):
    cfg=gear10.read_registered(root/'images'/(group+'.json'))
    if cfg['camera_calibration']!='trusted':raise ValueError('calibration')
    items=cfg['views']
    for x in items:
        for k in ['image','mask']:
            path=P(x[k])
            if path.parent!=root/'images' or path.suffix!='.png':raise ValueError('non-image')
    check([x['front'] for x in items if x['split']=='fit'],[x['front'] for x in items if x['split']=='audit'])
    return items

def images(ref):
    import cadquery as cq
    tri=d.mesh(cq.importers.importStep(ref).val())
    design_file=read(root/'plan/design.json')
    plans=design_file['plans']
    if set(plans)!={'base3','near5','info5'} or not np.allclose(design_file['audit'],AUDIT):
        raise ValueError('unexpected camera protocol')
    cache={}
    for name,fit in plans.items():
        check(fit,AUDIT)
        views=[]
        for split,fronts in [('fit',fit),('audit',AUDIT)]:
            for f in fronts:
                key=split+hashlib.sha256(json.dumps(f).encode()).hexdigest()[:12]
                if key not in cache:
                    row=render(tri,f,out,key,split=split)
                    d.View(row)
                    for k in ('image','mask'):row[k]=P(row[k]).name
                    cache[key]=row
                views.append(cache[key])
        put(name+'.json',dict(synthetic=True,camera_calibration='trusted',views=views))

def run(group,budget,mode,K=None):
    items=scene(group.split('_',1)[-1])
    point=None
    if mode=='matched':
        traj=read(root/('wall_'+group)/'trace.json')
        point=[x for x in traj if x['n']<=K][-1]
    start=time.monotonic()
    with Trace(items,point).installed() as observer:
        report=d.run(source,items,out/'native',trusted=True,initial_step=seed,max_seconds=budget,
                     pose=point is None,numeric=point is None,structural_ai=False)
    sec=time.monotonic()-start
    # The temporary work directory disappears on the checkpoint rename.
    registered=read(out/'native/registered_views.json')
    for x in registered['views']:
        for key in ('image','mask'):x[key]='../../images/'+P(x[key]).name
    put('native/registered_views.json',registered)
    if report.get('additional_api_calls')!=0 or report['status'] not in ('accept','rollback') or report.get('audit_error'):
        raise RuntimeError(str(report.get('reason') or report.get('audit_error') or report['status']))
    m,q,R,af,accepted=observer.candidate
    if not report['commit_authorized'] or accepted!=(report['status']=='accept') or len(af)!=len(AUDIT):
        raise ValueError('audit/commit inconsistency')
    # Frozen only after the native decision. Never substitute this into result.step.
    if accepted:shutil.copyfile(out/'native/result.step',out/'candidate.step')
    else:d.export(m,q,R,out/'candidate.step')
    if point is None:
        put('trace.json',observer.points)
        put('costs.json',observer.costs)
        point=observer.points[-1]
    else:
        if not np.allclose(R,point['R']) or not np.allclose(q,point['q']):raise ValueError('replay drift')
    if mode=='matched' and K==traj[-1]['n']:
        full=read(root/('wall_'+group)/'snapshot.json')
        if accepted!=full['accepted'] or not np.allclose(af,full['candidate_audit'],atol=1e-6):
            raise ValueError('native replay changed at the same endpoint')
    cost=point if mode=='wall' else read(root/('wall_'+group)/'costs.json')[K-1]
    put('snapshot.json',dict(point=point,cutoff_cost=cost,accepted=accepted,candidate_audit=af,
        evaluations=K if K is not None else observer.n,mode=mode,
        wall_seconds=sec,api_calls=0,tokens=0,original_budget=budget))

def score(ref,groups):
    from benchcad_core.scoring.iou import _load_normalized_mesh
    from offline_factorial import vox
    from geometry_metrics import aligned
    from solid_check import aligned_solid64
    import cadquery as cq
    truth=_load_normalized_mesh(P(ref))
    vt=vox(truth,np.eye(3))
    def euler(mesh):
        y=mesh.copy()
        y.merge_vertices()
        return int(y.euler_number) if y.is_watertight and y.is_winding_consistent else None
    def value(v):
        if not v.any() or not vt.any():raise ValueError('empty grid')
        return float((v&vt).sum()/(v|vt).sum())
    cache={}
    def evaluate(step):
        d.valid(cq.importers.importStep(str(step)).val())
        mesh=_load_normalized_mesh(step)
        key=hashlib.sha256(mesh.vertices.tobytes()+mesh.faces.tobytes()).hexdigest()
        if key not in cache:
            stats=aligned(mesh,truth)
            cache[key]=dict(iou=value(vox(mesh,np.eye(3))),valid=True,euler=euler(mesh),**stats,**aligned_solid64(mesh,truth,stats))
        return cache[key],mesh
    initial,mi=evaluate(seed)
    te=euler(truth)
    modes=['wall'] if role=='pilot_score' else ['wall','matched']
    for group in groups:
        for mode in modes:
            name=mode+'_'+group
            folder=root/name
            native=folder/'native'
            meta=read(folder/'snapshot.json')
            # A rollback retains the frozen original STEP (as in run106).
            final,_=evaluate(native/'result.step') if meta['accepted'] else (initial,mi)
            cand,mc=evaluate(folder/'candidate.step')
            pt=meta['point']
            R=np.array(pt['R'])
            p=value(vox(mi,R))
            s=value(vox(mc,R.T))
            put(name+'.json',dict(initial=initial,final=final,candidate=cand,reference_euler=te,
                pose_only=p,shape_only=s,interaction=cand['iou']-p-s+initial['iou']))
    put('done.json',dict(n=len(groups)*len(modes)))

if role=='preflight':
    import cadquery,trimesh,gear_api,geometry_metrics,solid_check,offline_factorial
    from benchcad_core.scoring.iou import _load_normalized_mesh
    expected='1.6.0' if P(main).name=='baseline160' else '1.1'
    if gear_api.__version__!=expected or P(d.__file__).resolve().parent!=P(main).resolve():
        raise RuntimeError('mixed releases')
    import inspect
    with Trace([]).installed():
        pass
    print('offline native preflight',expected,flush=True)
elif role=='plan':
    model,admission=host()
    put('design.json',dict(design(model,int(args[0])),admission=admission))
elif role=='render':images(args[0])
elif role=='diagnose':
    model,_=host()
    put('information.json',diagnostics(model,probes(model),scene(args[0])))
elif role=='wall':run(args[0],float(args[1]),role)
elif role=='matched':run(args[0],float(args[1]),role,int(args[2]))
elif role in ('score','pilot_score'):score(args[0],args[1:])
else:raise ValueError('worker')

