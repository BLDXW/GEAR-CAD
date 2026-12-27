"""Local identifiability of scaled CAD coordinates after nuisance elimination."""
import numpy as np

def reduced(J,N,w,prior,tol):
    """Eliminate nuisance modes with optional scalar or precision-root matrix prior.
    A matrix L describes independent nuisance calibration residual L @ delta.
    Zero rows/columns leave the corresponding modes unregularized.
    """
    w=np.sqrt(w);B=w[:,None]*N
    if np.ndim(prior)==0:
        if not np.isfinite(prior) or prior<0:raise ValueError('invalid nuisance prior')
        L=float(prior)*np.eye(N.shape[1]) if prior else np.empty((0,N.shape[1]))
    else:
        L=np.asarray(prior,float)
        if L.ndim!=2 or L.shape[1]!=N.shape[1] or not np.isfinite(L).all():raise ValueError('invalid nuisance precision root')
    k=L.shape[0]
    if k:B=np.vstack([B,L])
    U,s,_=np.linalg.svd(B,full_matrices=False)
    Q=U[:,s>tol]
    T=np.vstack([w[:,None]*J,np.zeros((k,J.shape[1]))])
    return T-Q@(Q.T@T),Q

def assess(keys,J,N,w,prior=0.,tol=1e-8,minimum=.1):
    if not (np.isfinite(minimum) and minimum>0): raise ValueError('invalid sensitivity')
    A,_=reduced(J,N,w,prior,tol)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    threshold=max(minimum,tol)
    keep=s>threshold
    invisible=np.eye(len(keys))-V[keep].T@V[keep]
    ambiguous=[name for name,col in zip(keys,invisible.T) if np.linalg.norm(col)>1e-6]
    return dict(fields=list(keys),H=(A.T@A).tolist(),s=s.tolist(),
                rank=int(keep.sum()),threshold=threshold,unresolved=ambiguous,
                lost_projector=invisible.tolist())
