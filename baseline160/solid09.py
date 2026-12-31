"""CRAFT axis-aligned feature solids and calibrated pinhole projections (mm)."""
import numpy as np
import cadquery as cq
import cv2

def camera(eye,target):
    z=np.subtract(target,eye).astype(float)
    z/=np.linalg.norm(z)
    x=np.cross(z,[0,0,1])
    if np.linalg.norm(x)<1e-9: x=np.array([1.,0,0])
    x/=np.linalg.norm(x)
    R=np.array([x,np.cross(z,x),z])
    return dict(K=[[680,0,192],[0,680,192],[0,0,1]],R=R.tolist(),
                t=(-R@eye).tolist(),width=384,height=384)

def build(features):
    body=None
    for f in features:
        p=f['p']
        op=f['op']
        if not all(np.isfinite(v) and abs(v)<1e7 for v in p.values()):
            raise ValueError('invalid parameter')
        if any(p[k]<=0 for k in ('w','l','r','h') if k in p):
            raise ValueError('nonpositive dimension')
        w=cq.Workplane('XY',origin=(p['x'],p['y'],p['z']))
        if op in ('box','add_box','cut_box'):
            part=w.box(p['w'],p['l'],p['h'],centered=(True,True,False)).val()
        elif op in ('cylinder','add_cylinder','cut_cylinder'):
            axis = f.get('axis','z')
            if axis not in ('x','y','z'):
                raise ValueError('Invalid cylinder axis')
            direction = {'x':(1,0,0),'y':(0,1,0),'z':(0,0,1)}[axis]
            part=cq.Solid.makeCylinder(p['r'],p['h'],(p['x'],p['y'],p['z']),direction)
        else: raise ValueError(op)
        if body is None: body=part
        else:
            cut=op.startswith('cut_')
            prev=body.Volume()
            body=body.cut(part) if cut else body.fuse(part)
            if abs(body.Volume()-prev)<1e-8: raise ValueError('ineffective feature '+f['id'])
        if not body.isValid() or len(body.Solids())!=1 or body.Volume()<=0:
            raise ValueError('expected one valid solid')
    if body is None: raise ValueError('empty plan')
    return body

def mesh(body):
    verts,faces=body.tessellate(.03,.15)
    return np.array([v.toTuple() for v in verts])[faces]

def render(tris,v):
    """Rasterize with perspective-correct depth and diffuse headlight."""
    a=tris@np.asarray(v['R']).T+np.asarray(v['t']).reshape(3)
    if a[:,:,2].min()<=0: raise ValueError('geometry behind camera')
    q=a@np.asarray(v['K']).T
    uv=q[:,:,:2]/q[:,:,2:]
    h,w=v['height'],v['width']
    im=np.zeros((h,w),np.uint8)
    depth=np.zeros((h,w))
    normals=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    light=abs(normals[:,2])/np.maximum(np.linalg.norm(normals,axis=1),1e-12)
    for xy,z,shade in zip(uv,a[:,:,2],light):
        x0,y0=np.maximum(np.floor(xy.min(0)),0).astype(int)
        x1,y1=np.minimum(np.ceil(xy.max(0))+1,[w,h]).astype(int)
        if x1<=x0 or y1<=y0: continue
        (u,b),(c,d),(e,f)=xy
        det=(d-f)*(u-e)+(e-c)*(b-f)
        if abs(det)<1e-10: continue
        y,x=np.ogrid[y0:y1,x0:x1]
        i=((d-f)*(x-e)+(e-c)*(y-f))/det
        j=((f-b)*(x-e)+(u-e)*(y-f))/det
        k=1-i-j
        inv=i/z[0]+j/z[1]+k/z[2]
        buf=depth[y0:y1,x0:x1]
        mask=(i>=-1e-8)&(j>=-1e-8)&(k>=-1e-8)&(inv>buf)
        buf[mask]=inv[mask]
        im[y0:y1,x0:x1][mask]=round(65+190*shade)
    return im

def png(im):
    return cv2.imencode('.png',im)[1].tobytes()
