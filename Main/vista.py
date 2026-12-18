"""Independent, fixed-frame local verifier for circular openings."""
import cv2
import numpy as np
from kernel import spec, require

EPS, DELTA = .001, .005

def compare(observed, intensity, predicted, appearance):
    def edge(a):
        return cv2.morphologyEx(a.astype('uint8'), cv2.MORPH_GRADIENT,
                                np.ones((3,3),'uint8')).astype(bool)
    def directed(a,b):
        if not a.any() or not b.any():
            return 0.
        d=cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,5)
        return float(np.exp(-d[a]/2).mean())
    a,b=edge(observed),edge(predicted)
    iou=float((observed & predicted).sum()/max(1,(observed | predicted).sum()))
    boundary=(directed(a,b)+directed(b,a))/2
    tone=float(1-np.mean(np.abs(intensity-appearance)))
    return dict(iou=iou,edge=boundary,appearance=tone,
                score=.45*iou+.35*boundary+.20*tone)

def photo_frame(im,mask,K,R,t,p,target):
    _,_,h,holes=spec(p)
    x,y,r,_=holes[target]
    require((-R.T@t)[2]>h,'top view required')
    j,i=np.mgrid[-64:65,-64:65]
    X,Y=x+i*r/40,y+j*r/40
    H=K@np.column_stack((R[:,:2],t+h*R[:,2]))
    uv=cv2.perspectiveTransform(np.stack((X,Y),axis=-1),H).astype('float32')
    def sample(a):
        return cv2.remap(a,uv,None,cv2.INTER_LINEAR)
    require(sample(np.full_like(im,255) if mask is None else (mask>0).astype('uint8')*255).min()==255,'partial audit crop')
    gray=sample(im).astype(float)
    rho=np.hypot(i,j)
    inside,outside=[np.median(gray[m]) for m in (rho<18,rho>57)]
    require(abs(inside-outside)>=12,'weak aperture contrast')
    tone=np.clip((gray-outside)/(inside-outside),0,1)
    def score(q):
        u,v,s,_=spec(q)[3][target]
        require(max(abs(u-x),abs(v-y))+s<1.6*r,'outside audit crop')
        disk=(X-u)**2+(Y-v)**2<=s*s
        return compare(tone>.5,tone,disk,cv2.GaussianBlur(disk.astype(float),(5,5),1))
    return score

def depth_score(view,p,roi,eps):
    _,_,h,holes=spec(p)
    x,y,r=roi
    s=view.scale
    j,i,k=round(y*s),round(x*s),round(r*s)
    Y,X=np.mgrid[j-k:j+k+1,i-k:i+k+1]/s
    z=view.depth[j-k:j+k+1,i-k:i+k+1]
    model=np.zeros_like(X)
    for u,v,a,d in holes.values():
        model[(X-u)**2+(Y-v)**2<=a*a]=d
    return compare(z>eps,np.clip(z/h,0,1),model>0,model/h)

def gate(records):
    gains=np.array([v['after']['score']-v['before']['score'] for v in records])
    return bool(gains.size and np.isfinite(gains).all() and
                gains.mean()>EPS and gains.min()>=-DELTA)
