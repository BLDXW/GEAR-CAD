"""Fixed-candidate, common-observation uncertainty. Lower scores are better."""
import numpy as np
from gei import finite

def lower_gap(a,b,eps,w,cap):
    """Minimum loss(b)-loss(a) over a shared box of measurement shifts."""
    a,b,eps,w=map(finite,(a,b,eps,w))
    if not (a.ndim==1 and a.shape==b.shape==w.shape==eps.shape and
            np.all(eps>=0) and np.all(w>0) and np.isclose(w.sum(),1) and 0<cap<np.inf):
        raise ValueError('gap inputs')
    t=np.clip(np.stack([-eps,eps,a,b,a-cap,a+cap,b-cap,b+cap]),-eps,eps)
    return float(w@np.min(np.minimum(np.abs(b-t),cap)-np.minimum(np.abs(a-t),cap),axis=0))

def shortlist(residuals,eps,w,cap,margin,modes=None,radius=1.):
    gaps={a:{b:lower_gap(x,y,eps,w,cap) for b,y in residuals.items() if b!=a}
          for a,x in residuals.items()}
    if modes is not None:
        if not np.isfinite(radius) or radius<=0: raise ValueError('camera radius')
        for a in gaps:
            for b in gaps[a]:
                M,H=finite(modes[a]),finite(modes[b])
                if M.shape!=H.shape or M.ndim!=2 or len(M)!=len(w): raise ValueError('modes')
                penalty=radius*(np.linalg.norm(M,axis=1)+np.linalg.norm(H,axis=1))
                gaps[a][b]-=float(w@penalty)
    live=[a for a in gaps if not any(gaps[b][a]>margin for b in gaps if b!=a)]
    return live,gaps

def verify_cue(measurement,programs):
    """A fresh, independent geometric measurement; all compatible alternatives survive."""
    if measurement is None:
        return None
    value,error,pred=measurement
    if set(pred)!=set(programs) or error<0 or finite([value,error,*pred.values()]).ndim!=1:
        raise ValueError('invalid cue')
    matches=[k for k,x in pred.items() if abs(value-x)<=error]
    return matches[0] if len(matches)==1 else None
