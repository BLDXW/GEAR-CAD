"""Synthetic registered cameras and fit-only diagnostics. No scoring inputs."""
from pathlib import Path
import math, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
import direct12 as d
from view_geometry import FRONTS,basis
from observation13 import EvidenceFrame, project_nuisance,rank_observations

SCALE=.90  # greater than sqrt(3)/2, for every normalized solid and rotation
I=np.eye(3)
unit=lambda x:np.asarray(x,float)/np.linalg.norm(x)
BASE=[unit(x).tolist() for x in FRONTS[:3]]
AUDIT=[unit(x).tolist() for x in [(1,-3,-2),(3,1,-1)]]
def gap(a,b):
    return float(np.degrees(np.arccos(np.clip(abs(unit(a)@unit(b)),0,1))))
def groups(fronts,axis=False):
    result=[]
    for i,f in enumerate(fronts):
        for g in result:
            dot=unit(f)@unit(fronts[g[0]])
            if (abs(dot) if axis else dot)>math.cos(math.radians(5)):
                g.append(i)
                break
        else:result.append([i])
    return result

def pool(n):
    # Farthest undirected axes before information ranking. No data-dependent pruning.
    k=np.arange(1600)+.5
    z=k/1600
    a=k*math.pi*(3-math.sqrt(5))
    X=np.c_[np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z]
    X=X[(np.abs(X@np.array(AUDIT).T).max(1)<math.cos(math.radians(18))) &
        (np.abs(X).min(1)>.105)]
    out=[]
    for i in range(n):
        cosines=np.abs(X@np.array(BASE+out).T).max(1)
        j=int(cosines.argmin())
        if cosines[j]>math.cos(math.radians(7)):raise ValueError('insufficient distinct axes')
        out.append((X[j]*(-1 if i%2 else 1)).tolist())
    return out

def near(n):
    out=[]
    for i in range(n):
        u,v,f=basis(BASE[i%3])
        a=(i//3)*2.399963
        h=math.radians(2.0+.12*(i//3))
        out.append(unit(f+math.tan(h)*(math.cos(a)*u+math.sin(a)*v)).tolist())
    return out

def check(fit,audit):
    if not np.allclose(audit,AUDIT) or not np.allclose(fit[:3],BASE):
        raise ValueError('unexpected split')
    if min(gap(a,b) for a in fit for b in audit)<17.99:raise ValueError('audit leakage')
    if len(set(tuple(np.round(unit(f),7)) for f in fit))!=len(fit):raise ValueError('duplicate fit')
    if len(groups(BASE,True))!=2:raise ValueError('wrong official axes')

def camera(f,side):
    return dict(front=f,projection='orthographic',parallel_scale=SCALE,
                width=side,height=side,size=[side,side])
def render(tri,f,path,key,side=256,split='fit'):
    cam=camera(f,side)
    im=d.ortho(d.posed_triangles(tri,I,True),cam)
    m=im>0
    if m[[0,-1]].any() or m[:,[0,-1]].any() or not m.any():raise ValueError('empty/clipped')
    paths=[path/(key+t+'.png') for t in ('','_mask')]
    Image.fromarray(im).convert('RGB').save(paths[0])
    Image.fromarray(m.astype('uint8')*255).save(paths[1])
    return dict(cam,split=split,group=key,image=str(paths[0]),mask=str(paths[1]))

def probes(model,step=.035):
    result=[]
    for j,(name,*_) in enumerate(model.fields):
        e=np.zeros_like(model.q)
        for h in (step,.0175,.00875):
            e[j]=h
            try:
                result.append((name,d.mesh(model.build(e)),d.mesh(model.build(-e)),h))
                break
            except (ValueError,RuntimeError,d.Unsupported):pass
    return result

def columns(view,tri,P):
    # Frozen row weights are applied outside. Four shared nuisance directions.
    h=.025
    def rotation(axis,s):
        return view.residual(tri,Rotation.from_rotvec(axis*s).as_matrix())
    def zoom(s):
        return view.residual(tri,I,dict(view.v,parallel_scale=SCALE*math.exp(s)))
    N=[(rotation(axis,h)-rotation(axis,-h))/(2*h) for axis in I]
    N.append((zoom(h)-zoom(-h))/(2*h))
    J=[(view.residual(a,I)-view.residual(b,I))/(2*t) for _,a,b,t in P]
    return np.column_stack(J+N).astype(float)

def design(model,stage):
    # Purely hypothetical images from the cached CAD only.
    P=probes(model)
    tri=d.mesh(model.initial)
    candidates=pool(10 if stage==1 else 54)
    H=np.zeros((len(P),len(P)))
    options=[]
    with tempfile.TemporaryDirectory() as tmp:
        for i,f in enumerate(BASE+candidates):
            if not P:break
            try:
                v=d.View(render(tri,f,Path(tmp),'design',64),maxsize=64,cache_size=1)
            except ValueError as exc:
                if 'foreground' in str(exc):continue
                raise
            frame=EvidenceFrame(model.initial,[v],[1.],[[0]],I,triangles=tri)
            C=columns(v,tri,P)*frame.scale[:,None]
            B=project_nuisance(C[:,:-4],C[:,-4:])[0]
            # Compress without changing J'J. Opposite base directions split silhouette weight.
            if i<2:B[:v.mask.size]/=math.sqrt(2)
            if i<3:H+=B.T@B
            else:options.append(dict(id=str(i-3),jacobian=np.linalg.qr(B,mode='r')))
    def choose(opts,limit):
        picks=rank_observations(H,opts,limit=limit) if P else []
        for x in picks:
            B=next(c['jacobian'] for c in opts if c['id']==x['id'])
            H[:]+=B.T@B
        return picks
    # Stage 2 keeps exactly the same first two as stage 1.
    ranking=choose([o for o in options if int(o['id'])<10],2)
    def fill(n):
        used={int(x['id']) for x in ranking}
        for i in range(len(candidates)):
            if len(ranking)>=n:break
            if i not in used:ranking.append(dict(id=str(i),fallback='coverage_only'))
    fill(2)
    if stage==2:
        ranking.extend(choose([o for o in options if o['id'] not in {x['id'] for x in ranking}],44))
        fill(46)
    comp=[candidates[int(x['id'])] for x in ranking]
    plans={}
    if stage==1:plans['base3']=BASE
    for count in ([5] if stage==1 else [4,8,24,49]):
        for k,L in [('near',near(count-3)),('info',comp[:count-3])]:
            f=BASE+L
            check(f,AUDIT)
            plans[k+str(count)]=f
    return dict(plans=plans,ranking=ranking,ai_future_only=ai_config(),fields=[x[0] for x in P],audit=AUDIT,
                scale=SCALE,synthetic=True,ai_initialization='frozen',ai_new_views=0)

def summarize(H):
    val,V=np.linalg.eigh((H+H.T)/2)
    s=np.sqrt(np.maximum(val,0))
    kept=s>max(.015,.015*s[-1])
    leverage=(V[:,kept]**2).sum(1)
    singular=bool(s[0]<=max(1e-9,1e-7*s[-1]))
    return dict(lambda_min=float(s[0]**2),effective_rank=int(kept.sum()),
                jac_condition=None if singular else float(s[-1]/s[0]),singular=singular,
                sigma=s.tolist(),leverage=leverage.tolist(),sensitivity=np.sqrt(np.maximum(H.diagonal(),0)).tolist(),
                weakest=V[:,0].tolist(),matrix=H.tolist())

def diagnostics(model,P,items):
    # Same q=0, R=I, fields, scale and pixels across arms. Never used by the solver.
    fit=[d.View(x,cache_size=2) for x in items if x['split']=='fit']
    fronts=[x.v['front'] for x in fit]
    G=groups(fronts);A=groups(fronts,True)
    w=np.array([1./len(next(g for g in G if i in g))/len(G) for i in range(len(fit))])
    tri=d.mesh(model.initial)
    frame=EvidenceFrame(model.initial,fit,w,G,I,triangles=tri)
    labels=[x[0] for x in P]
    out=dict(fields=labels,host_fields=[x[0] for x in model.fields],untested=[x[0] for x in model.fields if x[0] not in labels],
             steps=[x[-1] for x in P],fit_axes=len(A),directed_groups=len(G),
             visible_faces=len(frame.visible),multi_group_faces=sum(len(g)>1 for g in frame.visible.values()),
             assigned_fraction=min(1.,frame.localization()['assigned_fraction']))
    if not P:return out
    M=np.zeros((len(P)+4,)*2)
    per=[]
    for i,v in enumerate(fit):
        C=columns(v,tri,P)*frame.scale[frame.slices[i],None]
        # Equalize groups within each unoriented silhouette axis, retain directed edge evidence.
        axis=next(g for g in A if i in g)
        C[:v.mask.size]*=math.sqrt(1/(len(A)*w[axis].sum()))
        C*=math.sqrt(w[i])
        m=C.T@C
        M+=m
        per.append(dict(gram=m.tolist(),visible_faces=len(set(np.unique(frame.observations[i]['ids']))-{-1})))
    raw=M[:-4,:-4]
    def reduced(k):
        B=M[:-4,len(P):len(P)+k]
        return raw-B@np.linalg.pinv(M[len(P):len(P)+k,len(P):len(P)+k],rcond=1e-10)@B.T
    H=reduced(4)
    stats=summarize(H)
    count=sum(x>=.9 for x in stats['leverage'])
    den=max(1e-12,np.trace(raw))
    return dict(out,**stats,per_view=per,raw=summarize(raw),pose_reduced=summarize(reduced(3)),
                pose_loss=float(1-np.trace(reduced(3))/den),pose_scale_loss=float(1-np.trace(H)/den),
                identifiable=count,identifiable_rate=count/len(model.fields),tested_rate=len(P)/len(model.fields))


def ai_config():
    """Future low-effort capture list, independent of CAD and scores. No generation."""
    axes=[BASE[0],BASE[2]]+pool(6)
    return dict(priority=8,control=4,effort='low',fronts=axes,control_indices=[0,1,2,3],
                used_in_current_run=False,api_enabled=False)
