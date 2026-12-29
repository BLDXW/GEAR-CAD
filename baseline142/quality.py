"""Heuristic reliability for uncalibrated relative-depth predictions."""
import numpy as np

def consistency(i,u,v,D,V,K,R,t,tau=.03):
    x=np.linalg.solve(K[i],np.array([u,v,1.]))
    X=R[i].T@(D[i,v,u]*x/x[2]-t[i])
    errors=[]
    for j in range(len(D)):
        if i==j: continue
        p=K[j]@(R[j]@X+t[j])
        if p[2]<=0 or not np.isfinite(p).all(): continue
        a,b=np.rint(p[:2]/p[2]).astype(int)
        if not (0<=a<D.shape[2] and 0<=b<D.shape[1] and V[j,b,a]): continue
        z=float(D[j,b,a])
        if p[2]>z*(1+tau): continue  # possible occlusion
        errors.append(abs(p[2]-z)/max(z,p[2]))
    if not errors: return .5
    return float(1/(1+(np.median(errors)/tau)**2))

def attach(host,relative_quality,base_eps):
    """Keys must refer to fit rows only. Caller supplies standardized error scales."""
    keys={a.key for a in host.fit_rows}
    if not set(relative_quality)<=keys or set(base_eps)!=keys: raise ValueError('keys')
    if set(relative_quality)&set(host.direct_keys): raise ValueError('prediction cannot authorize')
    eps={}
    for a in host.fit_rows:
        q=relative_quality.get(a.key,1.)
        b=base_eps[a.key]
        if not 0<q<=1 or not 0<b<np.inf: raise ValueError('quality')
        eps[a.key]=float(b/np.sqrt(q))
    host.uncertainty=eps
    # Replace depth weight, never multiply an already weighted GEI row.
    from dataclasses import replace
    host.fit_rows=[replace(a,weight=relative_quality.get(a.key,a.weight)) for a in host.fit_rows]
