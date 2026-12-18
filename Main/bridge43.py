"""Fit-only evidence + independent protected reference before permitting dimensional edit."""
from pathlib import Path
from image_io import read_image
import json,hashlib
import cv2,numpy as np
from history import load
from kernel import spec
from rim import detect
from photo import run
from itertools import combinations

def extract(file,ref='B',ref_bound=.16):
    path=Path(file)
    cfg=json.loads(path.read_text())
    if cfg.get('trusted_calibration') is not True or not 0<ref_bound<np.inf: raise ValueError('calibration')
    p=load(json.dumps(cfg['baseline']))
    w,l,h,holes=spec(p)
    target=cfg['target']
    if target==ref or len(holes)!=2 or 'ba' in cfg: raise ValueError('scope')
    rows=[]; groups=set(); hashes=set(); dirs=[]
    for v in cfg['views']:
        if v['split']!='fit': continue
        im=read_image(str(path.parent/v['image']),0)
        if im is None: raise ValueError('image')
        mask=None
        if 'mask' in v:
            mask=read_image(str(path.parent/v['mask']),0)
            if mask is None or mask.shape!=im.shape: raise ValueError('mask')
        key=hashlib.sha256(im.tobytes()).hexdigest()
        if v['group'] in groups or key in hashes: raise ValueError('duplicate')
        groups.add(v['group']);hashes.add(key)
        K,R,t=[np.array(v[k],float) for k in ('K','R','t')]
        if (K.shape!=(3,3) or R.shape!=(3,3) or t.shape!=(3,) or not all(np.isfinite(z).all() for z in [K,R,t])
            or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0
            or not np.allclose(K[2],[0,0,1]) or min(K[0,0],K[1,1])<=0): raise ValueError('pose')
        d=-R.T@t-np.r_[holes[target][:2],h]
        dirs.append(d/np.linalg.norm(d))
        records={}
        for name in (target,ref):
            m=detect(p,name,im,K,R,t,cfg.get('band',9),mask,True)
            if m is None: raise ValueError('visibility_or_edge')
            xyz=np.array([m['x'],m['y'],m['radius']])
            if name==ref and np.max(np.abs(xyz-holes[ref][:3]))>ref_bound:
                raise ValueError('reference_mismatch')
            records[name]=dict(xyr=xyz.tolist(),uv=np.mean(m['uv'],axis=0).tolist(),
                              scatter=m['tol'],count=len(m['uv']))
        rows.append(dict(group=v['group'],digest=key,records=records,image=im))
    if len(rows)<2 or min(u@v for u,v in combinations(dirs,2))>np.cos(np.deg2rad(5)):
        raise ValueError('baseline')
    for name in (target,ref):
        lo=np.max([np.array(z['records'][name]['xyr'])-z['records'][name]['scatter'] for z in rows],axis=0)
        hi=np.min([np.array(z['records'][name]['xyr'])+z['records'][name]['scatter'] for z in rows],axis=0)
        if (lo>hi).any(): raise ValueError('view_conflict')
    return rows

def checked(file,out,**kw):
    try: rows=extract(file,**kw)
    except ValueError as e: return dict(status='defer',reason=str(e))
    result=run(file,out)
    result['support']=[{k:v for k,v in r.items() if k!='image'} for r in rows]
    return result

def align(file,out,ref='B',max_shift=.3,spread=.04):
    """Restricted to one shared CAD-frame XY translation. No rotations or rescaling."""
    import tempfile
    f=Path(file)
    cfg=json.loads(f.read_text())
    if any(cfg.get(k) is not True for k in ('shared_xy_only','reference_trusted','joint_xy')):
        return dict(status='defer',reason='no_anchor_model')
    try: rows=extract(f,ref,max_shift)
    except ValueError as e: return dict(status='defer',reason=str(e))
    expected=np.array(spec(load(json.dumps(cfg['baseline'])))[3][ref][:3])
    e=np.array([r['records'][ref]['xyr'] for r in rows])-expected
    shift=np.median(e[:,:2],axis=0)
    if not 0<spread<np.inf or np.max(abs(e-np.r_[shift,0]))>spread:
        return dict(status='defer',reason='not_shared_xy')
    for v in cfg['views']:
        v['t']=(np.array(v['t'])+np.array(v['R'])@np.r_[shift,0.]).tolist()
        for k in ('image','mask'):
            if k in v: v[k]=str((f.parent/v[k]).resolve())
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d)/'aligned.json'
        temp.write_text(json.dumps(cfg))
        r=checked(temp,out,ref=ref,ref_bound=spread)
    r['fit_only_xy']=shift.tolist()
    return r
