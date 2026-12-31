"""Independent supplemental metric implementation, not VISTA authors' scorer."""
import itertools, math
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_closing,binary_fill_holes,binary_dilation
def sample(mesh,n,seed):
    v=np.asarray(mesh.vertices);t=v[np.asarray(mesh.faces)]
    a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    if not np.isfinite(a).all() or a.sum()<=0:raise ValueError("Empty/nonfinite mesh")
    rng=np.random.default_rng(seed)
    tri=t[rng.choice(len(t),n,p=a/a.sum())]
    u=rng.random((n,2));u[u.sum(axis=1)>1]=1-u[u.sum(axis=1)>1]
    return tri[:,0]+u[:,0,None]*(tri[:,1]-tri[:,0])+u[:,1,None]*(tri[:,2]-tri[:,0])
def normalize(mesh,seed):
    x=sample(mesh,10000,seed);c=x.mean(axis=0);r=np.linalg.norm(np.asarray(mesh.vertices)-c,axis=1).max()
    if r<=0:raise ValueError("Degenerate normalized mesh")
    return x/r-c/r,c,r
def basis(x):
    _,_,v=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)
    B=v.T
    if np.linalg.det(B)<0:B[:,-1]*=-1
    return B
def cube():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            r=np.eye(3)[:,perm]*np.array(signs)
            if np.linalg.det(r)>.5:yield r
def distances(x,y):
    a=cKDTree(y).query(x,workers=1)[0];b=cKDTree(x).query(y,workers=1)[0]
    return a,b
def cd(x,y):
    a,b=distances(x,y);return float((a.mean()+b.mean())/2)
def icp(x,y,R,t,iterations):
    tree=cKDTree(y)
    for _ in range(iterations):
        p=x@R.T+t;d,idx=tree.query(p);q=y[idx]
        u,s,v=np.linalg.svd((p-p.mean(0)).T@(q-q.mean(0)))
        rot=v.T@u.T
        if np.linalg.det(rot)<0:v[-1]*=-1;rot=v.T@u.T
        trans=q.mean(0)-p.mean(0)@rot.T
        R=rot@R;t=t@rot.T+trans
        if np.linalg.norm(rot-np.eye(3))+np.linalg.norm(trans)<1e-6:break
    return R,t
def aligned(pred,ref):
    # Deterministic surface sampling; 24 proper rotations, PCA+ICP.
    x,xc,xr=normalize(pred,12); y,yc,yr=normalize(ref,34)
    X,Y=x[::5],y[::5];bx,by=basis(x),basis(y)
    candidates=[]
    for c in cube():
        R=by@c@bx.T;t=np.zeros(3)
        R,t=icp(X,Y,R,t,12)
        candidates.append((cd(X@R.T+t,Y),R,t))
    best=None
    for _,R,t in sorted(candidates,key=lambda j:j[0])[:3]:
        R,t=icp(x[::2],y[::2],R,t,20);a,b=distances(x@R.T+t,y)
        val=float((a.mean()+b.mean())/2)
        if best is None or val<best[0]:best=(val,R,t,a,b)
    value,R,t,a,b=best
    A=((sample(pred,250000,56)-xc)/xr)@R.T+t
    B=(sample(ref,250000,78)-yc)/yr
    lo=np.minimum(A.min(0),B.min(0));hi=np.maximum(A.max(0),B.max(0))
    pitch=float((hi-lo).max()/120)
    center=(lo+hi)/2
    def raster(p):
        idx=np.floor((p-center)/pitch+64).astype(int)
        if (idx<0).any() or (idx>=128).any():raise ValueError("Aligned grid outside bounds")
        grid=np.zeros((128,128,128),bool);grid[tuple(idx.T)]=True
        grid=binary_closing(grid,structure=np.ones((3,3,3),bool))
        grid=binary_fill_holes(grid);grid=binary_dilation(grid,iterations=1)
        return grid
    A,B=raster(A),raster(B);union=np.logical_or(A,B).sum()
    if not union:raise ValueError("Empty aligned grid")
    def fscore(tau):
        p=float(np.mean(a<tau));r=float(np.mean(b<tau));return 2*p*r/(p+r) if p+r else 0.
    return dict(cd_aligned=value,aligned_iou128_approx=float(np.logical_and(A,B).sum()/union),
                cd_unaligned=cd(x,y),fscore_1pct=fscore(.01),fscore_2pct=fscore(.02),
                hausdorff95=max(float(np.quantile(a,.95)),float(np.quantile(b,.95))),
                hausdorff=max(float(a.max()),float(b.max())),alignment_rotation=R.tolist(),alignment_translation=t.tolist())
