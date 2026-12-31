"""GEAR fit-only view selection, independent of paid generation.

The coarse surface evidence is an estimated camera/depth proxy, not GT, a
certified B-Rep, or a claim that every CAD feature is recognized.
"""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

def direction(v):
    if v.get("projection") == "orthographic":
        x=np.asarray(v.get("front",[]),float)
    elif "R" in v:
        x=np.asarray(v["R"],float)[2]
    else:
        return None
    n=np.linalg.norm(x)
    return x/n if x.shape==(3,) and np.isfinite(x).all() and n>0 else None

def samples(v,limit=4096):
    """Same fit depth/confidence as GEAR; project to common camera-world gauge."""
    if v.get("projection")=="orthographic" or not all(k in v for k in ("depth_npz","K","R","t","mask")):
        return None
    with np.load(v["depth_npz"],allow_pickle=False) as f:
        d=np.asarray(f["depth"],float)*float(v.get("depth_scale",1.))
        c=np.asarray(f["confidence"],float)
    with Image.open(v["mask"]) as im:
        mask=np.asarray(im.convert("L").resize((d.shape[1],d.shape[0]),Image.Resampling.NEAREST))>127
    if c.shape!=d.shape:raise ValueError("depth confidence shape")
    valid=mask&np.isfinite(d)&(d>0)&np.isfinite(c)&(c>0)
    if valid.sum()<max(16,.08*mask.sum()):return None
    # Local depth variation only where both sides are valid. This is a
    # bounded feature cue, not an explicit hole classifier.
    log=np.zeros_like(d);log[valid]=np.log(d[valid])
    edge=np.zeros_like(d)
    for ax in (0,1):
        delta=np.abs(np.diff(log,axis=ax))
        if ax==0:
            good=valid[1:]&valid[:-1]; edge[1:]=np.maximum(edge[1:],delta*good)
            edge[:-1]=np.maximum(edge[:-1],delta*good)
        else:
            good=valid[:,1:]&valid[:,:-1];edge[:,1:]=np.maximum(edge[:,1:],delta*good)
            edge[:,:-1]=np.maximum(edge[:,:-1],delta*good)
    # Interior image edges supplement depth cues where a recessed feature is
    # visible but depth estimate is smooth; a robust cap bounds false edges.
    im=cv2.imread(str(v["image"]),cv2.IMREAD_GRAYSCALE)
    if im is not None:
        im=cv2.resize(im,(d.shape[1],d.shape[0]))
        eroded=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
        rgb_edge=cv2.dilate(cv2.Canny(im,50,120),np.ones((3,3),np.uint8))>0
        edge=np.maximum(edge,.04*(rgb_edge&eroded))
    yy,xx=np.where(valid)
    # Uniform and feature-biased samples, bounded in size; deterministic.
    uniform=np.linspace(0,len(yy)-1,min(limit*3//4,len(yy)),dtype=int)
    hot=np.flatnonzero(edge[yy,xx]>.025)
    hot=hot[np.linspace(0,len(hot)-1,min(limit//4,len(hot)),dtype=int)] if len(hot) else hot
    ids=np.unique(np.r_[uniform,hot]);y,x=yy[ids],xx[ids]
    K=np.asarray(v["K"],float);R=np.asarray(v["R"],float);t=np.asarray(v["t"],float)
    pts=(np.column_stack([x,y,np.ones(len(x))])@np.linalg.inv(K).T*d[y,x,None]-t)@R
    # Percentile confidence is relative within an image, not probability.
    lo,hi=np.percentile(c[valid],[10,90])
    w=np.ones(len(x)) if hi<=lo else .35+.65*np.clip((c[y,x]-lo)/(hi-lo),0,1)
    importance=1.+2.*np.clip(edge[y,x]/.06,0,1)
    return pts,w,importance,float(valid.sum()/max(1,mask.sum()))

def visual_proxy(v):
    """Bounded RGB-only interior edge cue; no semantic feature claim."""
    im=cv2.imread(str(v.get("image","")),cv2.IMREAD_GRAYSCALE)
    m=cv2.imread(str(v.get("mask","")),cv2.IMREAD_GRAYSCALE)
    if im is None or m is None:return None
    if im.shape!=m.shape:m=cv2.resize(m,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)
    m=m>127;y,x=np.where(m)
    if len(x)<16:return None
    ys=slice(y.min(),y.max()+1);xs=slice(x.min(),x.max()+1)
    img=cv2.resize(im[ys,xs],(96,96),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(m[ys,xs].astype(np.uint8),(96,96),interpolation=cv2.INTER_NEAREST)>0
    inner=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0
    e=(cv2.Canny(img,35,90)>0)&inner
    # Bounded preference for informative internal contours; does not punish
    # textureless flat surfaces or assume intensity edges are CAD features.
    desc=cv2.resize(e.astype(np.float32),(6,6),interpolation=cv2.INTER_AREA).ravel()
    strength=float(np.clip(12.*e.sum()/max(1,inner.sum()),0,1))
    return desc,strength

def select_views(items,*,minimum=4,maximum=8,coverage_target=.95, angular_target=.90):
    """Greedy weighted coverage + direction diversity. Never reads audit pixels.

    Saturating each cell at its best observation prevents counting a cluster
    of redundant photographs as additional coverage. Direction coverage is
    over available fit camera directions, not a claim about unseen surfaces.
    """
    if not 1<=minimum<=maximum<=8:raise ValueError("view bounds must satisfy 1<=min<=max<=8")
    fit=[v for v in items if v.get("split")=="fit"]
    if not fit:raise ValueError("No fit views")
    if len(fit)<=minimum:
        return fit,dict(method="all_fit_below_minimum",fit_count=len(fit),
                        selected_groups=[str(v.get("group",i)) for i,v in enumerate(fit)],selection_steps=[])
    dirs=[direction(v) for v in fit];n=len(fit)
    D=np.eye(n)
    for i,a in enumerate(dirs):
        for j,b in enumerate(dirs):
            if a is not None and b is not None:
                D[i,j]=np.exp(-((np.arccos(np.clip(a@b,-1.,1.)))/.65)**2)
    data=[];errors=[]
    for i,v in enumerate(fit):
        try:data.append(samples(v))
        except (OSError,ValueError,KeyError,np.linalg.LinAlgError) as exc:
            data.append(None);errors.append(dict(group=str(v.get("group",i)),reason=type(exc).__name__))
    allpts=[x[0] for x in data if x is not None]
    # Partial depth must not cause all no-depth views to look redundant.
    use_depth=len(allpts)>=max(2,int(np.ceil(.8*n)))
    areas=[{} for _ in fit];weights={};qu=np.ones(n)
    if use_depth:
        pts=np.concatenate(allpts);lo,hi=np.percentile(pts,[.5,99.5],axis=0)
        extent=max(float(max(hi-lo)),1.e-10);h=extent*.035
        for i,x in enumerate(data):
            if x is None:continue
            p,c,w,coverage=x;qu[i]=.5+.5*coverage
            keep=np.all((p>=lo-.15*extent)&(p<=hi+.15*extent),axis=1)
            for cell,conf,importance in zip(np.floor((p[keep]-lo)/h).astype(int),c[keep],w[keep]):
                if not np.all(np.abs(cell)<10000):continue
                key=tuple(cell)
                areas[i][key]=max(areas[i].get(key,0.),float(conf))
                weights[key]=max(weights.get(key,0.),float(importance))
    else:
        # Fallback: quality and camera angular complementarity. This does
        # not claim feature/3-D surface coverage without reliable depth.
        for i,v in enumerate(fit):
            qu[i]=float(np.clip(v.get("confidence",1.),.1,1.))
    proxy=[visual_proxy(v) for v in fit]
    importance=np.array([1.+.25*p[1] if p is not None else 1. for p in proxy])
    if not use_depth:
        for i,a in enumerate(proxy):
            for j,b in enumerate(proxy):
                if a is not None and b is not None:
                    affinity=np.exp(-np.linalg.norm(a[0]-b[0])/.20)
                    D[i,j]=.8*D[i,j]+.2*affinity
    total=sum(weights[k]*max(a.get(k,0.) for a in areas) for k in weights)
    if total<=0:use_depth=False
    seen={};angle=np.zeros(n);chosen=[];steps=[]
    for _ in range(min(n,maximum)):
        def proposal(i):
            ag=float(np.average(np.maximum(angle,D[i])-angle,weights=importance))
            cg=sum(weights[k]*max(0.,v-seen.get(k,0.)) for k,v in areas[i].items())/max(total,1e-12)
            gain=(.72*cg+.28*ag if use_depth else ag)*qu[i]
            return gain,cg,ag
        j=max((i for i in range(n) if i not in chosen),key=lambda i:(proposal(i)[0],-i))
        gain,cg,ag=proposal(j);chosen.append(j)
        for k,v in areas[j].items():seen[k]=max(seen.get(k,0.),v)
        angle=np.maximum(angle,D[j]);cover=sum(weights[k]*v for k,v in seen.items())/max(total,1e-12)
        steps.append(dict(group=str(fit[j].get("group",j)),gain=float(gain),geometry_gain=float(cg),
                          angular_gain=float(ag),observed_geometry_coverage=float(cover) if use_depth else None,
                          fit_direction_coverage=float(np.average(angle,weights=importance))))
        if len(chosen)>=minimum and (not use_depth or cover>=coverage_target) and np.average(angle,weights=importance)>=angular_target:break
    return [fit[i] for i in chosen],dict(method="weighted_observed_voxel_and_direction" if use_depth else "direction_and_2d_edge_fallback",
             fit_count=n,depth_view_count=len(allpts),selected_groups=[str(fit[i].get("group",i)) for i in chosen],
             selection_steps=steps,depth_errors=errors,coverage_target=coverage_target,angular_target=angular_target,
             interpretation="Coverage refers only to available fit observations; no unseen or ground-truth geometry.")
