"""Small rigid scenes. All tracks in processed pixel coordinates, fit views only."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.linalg import null_space
from scipy.sparse import lil_matrix

def poses(R,t,u):
    # World camera centres. Fix first pose, preserve first baseline length.
    C=-np.einsum('nji,nj->ni',R,t)
    b=C[1]-C[0]
    length=np.linalg.norm(b)
    if length<1e-7: raise ValueError('no baseline')
    d=b/length
    v=d+null_space(d[None,:])@u[:2]
    C[1]=C[0]+length*v/np.linalg.norm(v)
    C[2:]+=length*u[2:2+3*(len(R)-2)].reshape(-1,3)
    out=R.copy()
    out[1:]=Rotation.from_rotvec(u[2+3*(len(R)-2):].reshape(-1,3)).as_matrix()@R[1:]
    return out,-np.einsum('nij,nj->ni',out,C)

def project(K,R,t,X):
    p=(K@(R@X.T+t[:,:,None])).transpose(0,2,1)
    return p[:,:,:2]/np.maximum(p[:,:,2:],1e-7),p[:,:,2]

def triangulate(K,R,t,uv):
    P=K@np.concatenate([R,t[:,:,None]],axis=2)
    A=uv[:,:,:,None]*P[:,None,2:3,:]-P[:,None,:2,:]
    z=np.linalg.svd(A.transpose(1,0,2,3).reshape(uv.shape[1],-1,4),full_matrices=False)[2][:,-1]
    if np.any(abs(z[:,3])<1e-9): raise ValueError('infinite point')
    return z[:,:3]/z[:,3:]

def refine(K,R,t,uv,sigma=1.):
    K,R,t,uv=[np.asarray(a,float) for a in (K,R,t,uv)]
    n=len(K); m=len(uv[0]); k=6*n-7
    if n<2 or m<20 or uv.shape!=(n,m,2) or not np.isfinite(uv).all() or not 0<sigma<np.inf:
        raise ValueError('need >=20 independent complete tracks and positive pixel scale')
    held=np.arange(m)%4==0
    train=uv[:,~held]
    X=triangulate(K,R,t,train)
    if np.any(project(K,R,t,X)[1]<=0): raise ValueError('bad initial tracks')
    def fun(x):
        r,s=poses(R,t,x[:k])
        return ((project(K,r,s,x[k:].reshape(-1,3))[0]-train)/sigma).ravel()
    a=len(X)
    pattern=lil_matrix((2*a*n,k+3*a))
    pattern[:,:k]=1
    for j in range(a):
        for i in range(n):
            row=2*(i*a+j)
            pattern[row:row+2,k+3*j:k+3*j+3]=1
    sol=least_squares(fun,np.r_[np.zeros(k),X.ravel()],jac_sparsity=pattern.tocsr(),
        loss='soft_l1',x_scale='jac',max_nfev=120,ftol=1e-6)
    if not sol.success: raise ValueError('solver did not converge')
    r,s=poses(R,t,sol.x[:k])
    if np.any(project(K,r,s,sol.x[k:].reshape(-1,3))[1]<=0): raise ValueError('behind camera')
    def errors(rot,tr):
        h=uv[:,held]
        p,z=project(K,rot,tr,triangulate(K,rot,tr,h))
        if np.any(z<=0): raise ValueError('invalid validation tracks')
        return np.percentile(np.linalg.norm(p-h,axis=2),[50,90])
    before,after=errors(R,t),errors(r,s)
    if not (after[0]+1e-6<before[0] and after[1]<=before[1]+1e-6):
        raise ValueError('held tracks failed: keep original')
    J=sol.jac.toarray()
    B=J[:,:k].copy()
    for j in range(a):
        ix=np.array([2*(i*a+j)+q for i in range(n) for q in range(2)])
        M=J[ix,k+3*j:k+3*j+3]
        if np.linalg.cond(M)>1e6: raise ValueError('poor parallax')
        B[ix]-=M@np.linalg.lstsq(M,B[ix],rcond=None)[0]
    _,sv,V=np.linalg.svd(B,full_matrices=False)
    if sv[-1]<1e-6 or sv[0]/sv[-1]>1e6: raise ValueError('degenerate camera system')
    return dict(R=r,t=s,R0=R,t0=t,u=sol.x[:k],L=V.T/sv,K=K,
                before_px=before,after_px=after,track_sigma=sigma)

def camera_modes(state,predict,h=1e-4):
    """predict(R,t) -> standardized residual vector in GEI row order."""
    def f(x): return np.asarray(predict(*poses(state['R0'],state['t0'],x)),float)
    return np.column_stack([(f(state['u']+h*l)-f(state['u']-h*l))/(2*h) for l in state['L'].T])

def tracks(images,valid):
    import cv2
    detector=cv2.SIFT_create(nfeatures=3000)
    data=[detector.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),mask.astype('uint8')*255)
          for im,mask in zip(images,valid)]
    if any(d is None or len(d)<2 for _,d in data): raise ValueError('insufficient texture')
    matcher=cv2.BFMatcher()
    def pairs(x,y):
        return {a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(x,y,k=2) if a.distance<.72*b.distance}
    maps=[{i:i for i in range(len(data[0][0]))}]
    for _,d in data[1:]:
        p,q=pairs(data[0][1],d),pairs(d,data[0][1])
        maps.append({i:j for i,j in p.items() if q.get(j)==i})
    common=sorted(set.intersection(*(set(m) for m in maps)))
    if len(common)<20: raise ValueError('too few mutual matches')
    uv=np.array([[k[m[i]].pt for i in common] for (k,_),m in zip(data,maps)])
    good=np.ones(len(common),bool)
    for p in uv[1:]:
        _,mask=cv2.findFundamentalMat(uv[0],p,cv2.FM_RANSAC,1.5,.999)
        if mask is None: raise ValueError('no consensus')
        good &= mask.ravel().astype(bool)
    return uv[:,np.random.default_rng(42).permutation(np.where(good)[0])[:120]]

if __name__=='__main__':
    import argparse
    from pathlib import Path
    import hashlib
    p=argparse.ArgumentParser()
    p.add_argument('cache',type=Path)
    p.add_argument('--tracks',type=Path)
    p.add_argument('--sigma',type=float,default=1.)
    p.add_argument('--out',type=Path,default=Path('camera_ba.npz'))
    a=p.parse_args()
    with np.load(a.cache) as z:
        uv=np.load(a.tracks,allow_pickle=False) if a.tracks else tracks(z['rgb'],z['valid'])
        result=refine(z['K'],z['R'],z['t'],uv,a.sigma)
        with a.out.open('xb') as f:
            np.savez(f,**result,names=z['names'],cache_sha=hashlib.sha256(a.cache.read_bytes()).hexdigest())
        print('median and p90 px',result['before_px'],result['after_px'])
