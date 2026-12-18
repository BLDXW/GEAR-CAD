"""GEI 0.3. Pure decision core. Distances use the caller's fixed scale."""
from dataclasses import dataclass
import numpy as np

def finite(x):
    a = np.asarray(x, float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite")
    return a

def ray(K, R, t, uv, z):
    """Camera Z depth. Xc = R Xw + t, undistorted pixels."""
    if not np.isfinite(z) or z <= 0:
        raise ValueError("depth")
    d = np.linalg.solve(finite(K), np.r_[finite(uv), 1.])
    return finite(R).T @ (z*d/d[2] - finite(t))

def residual(kind, obs, pred, sigma):
    """None prediction means no corresponding hit, handled by caller."""
    if pred is None:
        return None
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma")
    a,b = finite(obs),finite(pred)
    if kind == 'normal':
        if a.shape != (3,) or b.shape != (3,) or min(np.linalg.norm(a),np.linalg.norm(b))==0:
            raise ValueError("normal")
        return float(np.arctan2(np.linalg.norm(np.cross(a,b)), a@b)/sigma)
    if kind not in ('depth','edge','mask') or a.ndim or b.ndim:
        raise ValueError("channel")
    return float((b-a)/sigma)

@dataclass(frozen=True)
class Atom:
    key: str
    group: str  # correlated camera cluster
    view: str
    owner: str  # frozen region, including unexplained background
    source: str # raw sample lineage
    kind: str
    weight: float

def weights(rows):
    if not rows or len({r.key for r in rows})!=len(rows):
        raise ValueError("keys")
    # One primary channel per raw sample. Derived channels for display only.
    if len({r.source for r in rows})!=len(rows):
        raise ValueError("duplicate lineage")
    w=finite([r.weight for r in rows])
    if min(w)<=0:
        raise ValueError("weights")
    groups={r.group for r in rows}
    for g in groups:
        m=np.array([r.group==g for r in rows])
        w[m]/=w[m].sum()*len(groups)
    return w

def project(A,tol):
    u,s,_=np.linalg.svd(A, full_matrices=False)
    return u[:,s>tol]

def diagnose(rows, r, J, N, *, tol, noise, radius, gain, contrast=None, prior=0.):
    """Fit rows only. J,N are derivatives wrt dimensionless coordinates.
    contrast maps allowed operation names to predicted residual changes.
    """
    if min(finite([tol,noise,radius,gain]))<=0:
        raise ValueError("positive policy required")
    w=weights(rows)**.5
    r,J,N=map(finite,(r,J,N))
    if r.shape!=w.shape or J.ndim!=2 or N.ndim!=2 or len(J)!=len(w) or len(N)!=len(w):
        raise ValueError("dimensions")
    if np.linalg.norm(w*r)<=noise:
        return 'keep',None
    if not np.isfinite(prior) or prior<0: raise ValueError('prior')
    k=N.shape[1] if prior else 0
    from information import reduced
    A,Q=reduced(J,N,w*w,prior,tol)
    def aug(x): return np.r_[w*x,np.zeros(k)]
    def perp(x):
        return x-Q@(Q.T@x)
    y=perp(aug(r))
    if np.linalg.norm(y)<=noise:
        return 'check_camera_or_scale',None
    U,s,V=np.linalg.svd(A,full_matrices=False)
    ok=s>tol
    d=-V[ok].T@((U[:,ok].T@y)/s[ok])
    d*=min(1.,radius/max(np.linalg.norm(d),1e-30))
    if y@y-np.linalg.norm(y+A@d)**2>=gain:
        return 'numeric',d
    def left(x):
        x=perp(x)
        return x-U[:,ok]@(U[:,ok].T@x)
    e=left(aug(r))
    if np.linalg.norm(e)<=noise:
        return 'relinearize_or_abstain',None
    choices=[]
    for name,c in (contrast or {}).items():
        c=finite(c)
        if c.shape!=w.shape:
            raise ValueError("contrast")
        h=left(aug(c))
        if np.linalg.norm(h)>noise and e@e-np.linalg.norm(e+h)**2>=gain:
            choices.append(name)
    return ('local_AI',sorted(choices)) if choices else ('unknown',None)

def packet(rows, changes, budget, costs):
    """One crop per group. Require full budget for a discriminating view."""
    w=weights(rows)
    best={}
    changes=finite(changes)
    if changes.shape!=w.shape: raise ValueError("changes")
    for v in sorted({r.view for r in rows}):
        ix=[i for i,r in enumerate(rows) if r.view==v]
        g=rows[ix[0]].group
        if any(rows[i].group!=g for i in ix) or costs[v]<=0:
            raise ValueError("view")
        score=sum(w[i]*changes[i]**2 for i in ix)/costs[v]
        if score>0 and costs[v]<=budget and (g not in best or score>best[g][0]):
            best[g]=(score,v)
    out=[]
    for _,v in sorted(best.values(),reverse=True):
        if costs[v]<=budget:
            out.append(v)
            budget-=costs[v]
    return out

def judge(rows, old, new, before, after, *, target, margin, guard, vista_tol, vista_eps=0.,
          valid, in_scope, cap=1.):
    """Lower GEI loss, higher VISTA scores. Return decision without mutation."""
    if not valid or not in_scope:
        return 'rollback:contract'
    if min(finite([margin,guard,vista_tol,vista_eps]))<0 or not np.isfinite(cap) or cap<=0:
        raise ValueError("policy")
    keys={r.key for r in rows}
    views={r.view for r in rows}
    if set(old)!=keys or set(new)!=keys or set(before)!=views or set(after)!=views:
        return 'rollback:coverage'
    w=weights(rows)
    def loss(data):
        return finite([cap if data[r.key] is None else min(abs(float(finite(data[r.key]))),cap) for r in rows])
    diff=loss(old)-loss(new)
    vd=finite([after[v]-before[v] for v in sorted(views)])
    if vd.mean()<=vista_eps or vd.min() < -vista_tol:
        return 'rollback:vista'
    if w@diff<=margin:
        return 'rollback:global'
    if target not in {r.owner for r in rows}:
        return 'rollback:no_target'
    for f in sorted({r.owner for r in rows}):
        m=np.array([r.owner==f for r in rows])
        delta=w[m]@diff[m]/w[m].sum()
        if (f==target and delta<=margin) or delta < -guard:
            return 'rollback:region'
    return 'accept'

def request(rows, r, J, N, contrasts, costs, budget, policy, crops, feature, revision):
    """Construct a restricted proposal request. crops maps view to fit-only URI."""
    action,data=diagnose(rows,r,J,N,contrast=contrasts,**policy)
    if action!='local_AI':
        return action,data
    w=weights(rows)**.5
    q=project(w[:,None]*finite(N),policy['tol'])
    a=w[:,None]*finite(J)
    u=project(a-q@(q.T@a),policy['tol'])
    def independent(c):
        x=w*finite(c)
        x-=q@(q.T@x)
        return (x-u@(u.T@x))/w
    fields={n:independent(contrasts[n]) for n in data}
    chosen=packet(rows,np.linalg.norm(list(fields.values()),axis=0),budget,costs)
    if not chosen:
        return 'unknown',None
    return action,dict(revision=revision,feature=feature,operations=data,
        images=[crops[v] for v in chosen],evidence=[
        dict(key=a.key,view=a.view,kind=a.kind,residual=float(r[i]),
             contrast={n:float(h[i]) for n,h in fields.items()})
        for i,a in enumerate(rows) if a.view in chosen and a.owner==feature],
        instruction="Choose one listed operation on this feature or abstain. Return JSON only.")

def transact(base, patch, *, fit_groups, audit, evaluate, **policy):
    """Immutable revision ID. evaluate builds an isolated candidate and returns
    (candidate_id, kwargs_for_judge). No writes to the baseline permitted."""
    if not audit or set(fit_groups)&{a.group for a in audit}:
        return base,'rollback:split'
    if patch.get('revision')!=base or patch.get('feature')!=policy['target']:
        return base,'rollback:stale'
    try:
        candidate,values=evaluate(base,patch)
        if not candidate or candidate==base:
            return base,'rollback:revision'
        result=judge(audit,**values,**policy)
        return (candidate if result=='accept' else base),result
    except Exception as error:
        return base,'rollback:'+type(error).__name__

def bootstrap(rows, observations, pixels, cameras):
    """Sparse fit-only scene evidence before CAD exists; no CAD labels inferred."""
    w=weights(rows)
    out=[]
    for a,m in zip(rows,w):
        uv=finite(pixels[a.key])
        if uv.shape!=(2,):
            raise ValueError("pixel")
        value=finite(observations[a.key])
        record=dict(key=a.key,view=a.view,region=a.owner,uv=uv.tolist(),
                    kind=a.kind,value=value.tolist(),mass=float(m))
        if a.kind=='depth':
            record['point']=ray(*cameras[a.view],uv,float(value)).tolist()
        out.append(record)
    return out

def patch_ok(req, patch, bounds):
    """bounds[op][parameter] -> inclusive interval, verified by the host."""
    if set(patch)!={'revision','feature','op','params'}:
        return False
    if any(patch[k]!=req[k] for k in ('revision','feature')):
        return False
    op=patch['op']
    if not isinstance(op,str) or op not in req['operations'] or op not in bounds:
        return False
    p=patch['params']
    return isinstance(p,dict) and p.keys()==bounds[op].keys() and all(
        type(x) in (float,int) and np.isfinite(float(x)) and lo<=x<=hi
        for k,x in p.items() for lo,hi in [bounds[op][k]])

def linearize(render, x, step):
    """render returns (fixed-order standardized residuals, stable visibility signature)."""
    x,h=finite(x),finite(step)
    if x.ndim!=1 or x.shape!=h.shape or np.any(h<=0):
        raise ValueError("step")
    r,sig=render(x)
    r=finite(r)
    cols=[]
    for offset in np.diag(h):
        a,sa=render(x+offset)
        b,sb=render(x-offset)
        if sa!=sig or sb!=sig or finite(a).shape!=r.shape or finite(b).shape!=r.shape:
            raise ValueError("unstable correspondence")
        cols.append((finite(a)-finite(b))/(2*np.linalg.norm(offset)))
    return r,np.column_stack(cols) if cols else np.empty((len(r),0))
