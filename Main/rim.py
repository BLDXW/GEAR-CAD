"""Calibrated vertical-bore plate. World coordinates in mm. z=h is top."""
import numpy as np
import cv2
from kernel import spec

def first(p,C,d):
    """First material event on C+t*d for an exterior camera. None for free ray."""
    w,l,h,holes=spec(p)
    C=np.asarray(C,float); d=np.asarray(d,float)
    lo,hi=0.,np.inf
    for a,b,m in zip(C,d,(w,l,h)):
        if abs(b)<1e-12:
            if a<0 or a>m: return None
        else:
            t,u=sorted((-a/b,(m-a)/b))
            lo,hi=max(lo,t),min(hi,u)
    if lo>=hi: return None
    q=C+lo*d
    for name,(x,y,r,depth) in holes.items():
        v=q[:2]-[x,y]
        if v@v>=r*r-1e-9 or q[2]<h-depth-1e-9: continue
        a=d[:2]@d[:2]; b=v@d[:2]
        wall=lo+(-b+np.sqrt(b*b+a*(r*r-v@v)))/a if a>1e-15 else np.inf
        floor=(h-depth-C[2])/d[2] if depth<h and d[2]<-1e-12 else np.inf
        if min(wall,floor)>=hi-1e-9: return None
        return (wall,name,'wall') if wall<floor else (floor,name,'floor')
    return lo,'plate','surface'

def geometry(p,name,theta,K,R,t):
    _,_,h,holes=spec(p)
    x,y,r,_=holes[name]
    u=np.stack((np.cos(theta),np.sin(theta)),axis=-1)
    X=np.column_stack(([x,y]+r*u,np.full(len(u),h)))
    Y=(X@R.T+t)@K.T
    if np.min(Y[:,2])<=0: raise ValueError('behind camera')
    P=Y[:,:2]/Y[:,2:]
    T=(np.column_stack((-u[:,1],u[:,0],np.zeros(len(u))))@R.T)@K.T
    T=T[:,:2]-P*T[:,2:]
    n=np.stack([T[:,1],-T[:,0]],axis=1)
    n/=np.linalg.norm(n,axis=1)[:,None]
    return P,n

def detect(p,name,im,K,R,t,band=9,mask=None,joint=False):
    """Only upper lip, convex stock. All entries from top half-space are unobstructed by CAD."""
    _,_,h,holes=spec(p)
    x,y,r,_=holes[name]
    C=-R.T@t
    if C[2]<=h or (C[2]-h)/np.linalg.norm(C-[x,y,h])<.25: return None
    theta=np.arange(72)*np.pi/36
    P,n=geometry(p,name,theta,K,R,t)
    if not 2<=band<=40: raise ValueError('band outside 2..40 px')
    # Search tubes must be narrow relative to projected rim and stay on the face.
    if np.linalg.norm(P-P.mean(0),axis=1).min()<=band+2: return None
    w,l,_,_=spec(p)
    face=np.array([[0,0,h],[w,0,h],[w,l,h],[0,l,h]])
    corners=(face@R.T+t)@K.T
    if np.min(corners[:,2])<=0: return None
    polygon=(corners[:,:2]/corners[:,2:]).astype('float32')
    if any(cv2.pointPolygonTest(polygon,tuple(pt),True)<=band+1 for pt in P): return None
    # Reject search bands that could capture a different rim.
    for other in holes:
        if other!=name:
            B,_=geometry(p,other,theta,K,R,t)
            if np.linalg.norm(P[:,None]-B,axis=-1).min()<2*band: return None
    smooth=cv2.GaussianBlur(im,(5,5),1.)
    gradients=[cv2.Sobel(smooth,cv2.CV_32F,a,b,ksize=3)/8 for a,b in [(1,0),(0,1)]]
    steps=np.arange(-band,band+0.25,.5)
    grid=(P[:,None]+n[:,None]*steps[None,:,None]).astype('float32')
    G=np.stack([cv2.remap(g,grid,None,cv2.INTER_LINEAR) for g in gradients],axis=-1)
    strength=np.abs(np.sum(G*n[:,None],axis=-1))
    H,W=im.shape
    used=set(); samples=[]
    for j,s in enumerate(strength):
        a,b=grid[j].T
        if not ((a>=2)&(a<W-2)&(b>=2)&(b<H-2)).all(): continue
        if mask is not None and not mask[np.rint(b).astype(int),np.rint(a).astype(int)].all(): continue
        k=int(np.argmax(s))
        if k==0 or k==len(s)-1 or s[k]<8 or s[k]<.87*np.linalg.norm(G[j,k]): continue
        if np.max(s[abs(steps-steps[k])>=3],initial=0)>.8*s[k]: continue
        key=tuple(np.rint(grid[j,k]).astype(int))
        if key in used: continue
        used.add(key)
        left,mid,right=s[k-1:k+2]
        delta=.25*(left-right)/min(float(left-2*mid+right),-1e-6)
        u=P[j]+n[j]*(steps[k]+delta)
        ray=R.T@np.linalg.solve(K,np.r_[u,1.])
        if ray[2]>=-1e-8: continue
        point=C+ray*((h-C[2])/ray[2])
        radius=np.linalg.norm(point[:2]-[x,y])
        samples.append((j,u,radius,point[:2]))
    if len(samples)<24: return None
    px=r/np.median(np.linalg.norm(P-P.mean(axis=0),axis=1))
    raw=np.stack([s[3] for s in samples])-[x,y]
    def circle(points):
        A=np.column_stack((2*points,np.ones(len(points))))
        if np.linalg.matrix_rank(A)<3: raise ValueError('collinear')
        return np.linalg.lstsq(A,(points**2).sum(1),rcond=None)[0][:2]
    estimate=circle(raw) if joint else np.zeros(2)
    values=np.linalg.norm(raw-estimate,axis=1)
    med=np.median(values)
    tol=max(px*1.5,3*np.median(abs(values-med)))
    if tol>px*3: return None
    good=[s for s,v in zip(samples,values) if abs(v-med)<=tol]
    if len(good)<24 or len({s[0]//9 for s in good})<6: return None
    idx=np.array([s[0] for s in good])
    # Estimate centre as a diagnostic, never silently absorb misregistration.
    points=np.stack([s[3] for s in good])-[x,y]
    center=circle(points)
    if np.linalg.norm(center)>(.65*band if joint else 1.5)*px: return None
    if not joint: center=np.zeros(2)
    lengths=np.linalg.norm(points-center,axis=1)
    return dict(theta=theta[idx],uv=np.stack([s[1] for s in good]),normal=n[idx],
                x=float(x+center[0]),y=float(y+center[1]),
                radius=float(np.median(lengths)),tol=float(tol))

def open_fraction(r,h,alpha):
    """Orthographic aperture overlap fraction. alpha in radians from hole axis."""
    if not (r>0 and h>0 and 0<=alpha<=np.pi/2): raise ValueError('aperture')
    u=min(1.,h*np.tan(alpha)/(2*r))
    return float(2/np.pi*(np.arccos(u)-u*np.sqrt(1-u*u)))

def camera_in_cad(R,t,alignment):
    # X_BA = scale * Q @ X_CAD + offset
    Q=np.asarray(alignment.get('Q',np.eye(3)),float)
    offset=np.asarray(alignment.get('offset',[0,0,0]),float)
    scale=alignment.get('scale',1.)
    if not (Q.shape==(3,3) and np.allclose(Q.T@Q,np.eye(3),atol=1e-6)
            and np.linalg.det(Q)>0 and offset.shape==(3,) and np.isfinite(offset).all()
            and 0<scale<np.inf): raise ValueError('invalid similarity')
    return R@Q,(R@offset+t)/scale
