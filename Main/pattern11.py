"""Fit-only evidence and bounded enumeration of linear CAD patterns."""
from itertools import permutations
import time

import numpy as np
from PIL import Image

from view_geometry import basis
from observation13 import axis_count, axis_groups, scores


def linear_runs(profile):
    """Pair nearby contrast edges, then measure runs of equally spaced bands."""
    span = np.ptp(profile)
    if span < 30:
        return []
    edges = np.flatnonzero(np.abs(np.diff(profile.astype(float))) > max(18, .23*span))
    if not 4 <= len(edges) <= 96:
        return []
    runs = []
    for gap in (1, 3, 5):
        merged = [float(a.mean()) for a in np.split(edges, np.flatnonzero(np.diff(edges)>gap)+1)]
        for left in range(len(merged)-3):
            for right in range(left+4,min(left+25,len(merged)+1)):
                x = np.asarray(merged[left:right])
                pitch = (x[-1]-x[0])/(len(x)-1)
                if pitch < max(5, 2*gap) or x[-1]-x[0] < len(profile)*.11:
                    continue
                err = np.abs(x-x[0]-pitch*np.arange(len(x)))
                if max(err) <= max(1.5,.13*pitch):
                    runs.append((len(x),pitch))
    return runs


def measure_period(v, direction):
    """Independent image scans parallel to the projection of a source axis."""
    if v.v.get('split')!='fit':
        raise ValueError('non-fit image in pattern scan')
    u,b,_ = basis(v.v['front'])
    with Image.open(v.v['image']) as photo:
        photo.thumbnail((512,512))
        image = np.asarray(photo.convert('L'))
    h,w = image.shape
    scale = 2*v.v.get('parallel_scale',.55)
    d = np.array([u@direction*w,b@direction*h])/scale
    mag = np.linalg.norm(d)
    if mag < .4*min(w,h)/scale:
        return None
    d /= mag
    normal = np.array([-d[1],d[0]])
    t = np.arange(-max(w,h),max(w,h))
    count = []
    for shift in np.linspace(-.4,.4,39)*min(w,h):
        xy = np.rint([w/2,h/2]+t[:,None]*d+normal*shift).astype(int)
        x,y = xy.T
        ok = (x>=0)&(x<w)&(y>=0)&(y<h)
        line = image[y[ok],x[ok]]
        if len(line)<32:
            continue
        runs = linear_runs(line)
        if runs:
            count.append(max(runs,key=lambda a:(a[0],a[1])))
    if len(count)<3:
        return None
    n,pitch = map(np.array,zip(*count))
    keep = abs(pitch-np.median(pitch))<.15*np.median(pitch)
    if keep.sum()<3:
        return None
    return dict(lines=int(keep.sum()), count=int(np.median(n[keep])),
                pitch=float(np.median(pitch[keep])/mag))


def pattern_geometry(shape):
    """Recognize a rectangular extrusion with evenly spaced rectangular ribs.
    Infer axes from B-rep vertices, with no names or external dimensions.
    An exact solid comparison is required before generating alternative counts.
    """
    if len(shape.Faces())>180 or any(f.geomType()!='PLANE' for f in shape.Faces()):
        return None
    xyz=np.array([p.toTuple() for p in shape.Vertices()])
    extent=np.ptp(xyz,axis=0)
    axes=[p[np.unique(np.round((p-p.min())/extent.max(),7),return_index=True)[1]] for p in xyz.T]
    for a,b,c in permutations(range(3)):
        if len(axes[a])!=2 or len(axes[b])!=3 or len(axes[c])<6:
            continue
        # The two outside corners on the unsupported side identify each layer.
        for side in (-1,1):
            end=xyz[:,b].max() if side==-1 else xyz[:,b].min()
            z=xyz[np.isclose(xyz[:,b],end,rtol=0,atol=1e-6),c]
            z=z[np.unique(np.round(z,7),return_index=True)[1]]
            if len(z)%2 or not 6<=len(z)<=40:
                continue
            steps=np.diff(z)
            if not np.allclose(steps[::2],steps[0]) or not np.allclose(steps[1::2],steps[1]):
                continue
            if not np.isclose(z.mean(),(xyz[:,c].min()+xyz[:,c].max())/2,atol=1e-6):
                continue
            wall=np.diff(axes[b])[0 if side==-1 else 1]
            return dict(axes=[a,b,c],side=side,extent=extent.tolist(),
                        center=((xyz.min(axis=0)+xyz.max(axis=0))/2).tolist(),
                        count=len(z)//2, thickness=float(steps[0]), wall=float(wall),
                        span=float(z[-1]-z[0]-steps[0]))
    return None


def program(geometry,count,extent,wall,span,thickness):
    """One parametric solid. Equal margins and bounded count are explicit."""
    a,b,c=geometry['axes']
    side=geometry['side']
    def ordered(x,y,z):
        values=['']*3
        values[a],values[b],values[c]=x,y,z
        return '('+', '.join(values)+')'
    return f"""import cadquery as cq
length = {float(extent[a])}
depth = {float(extent[b])}
height = {float(extent[c])}
web = {float(wall)}
span = {float(span)}
thickness = {float(thickness)}
count = {int(count)}
pitch = span / (count - 1)
result = cq.Workplane("XY").box{ordered('length','web','height')}.translate({ordered('0',str(side)+' * (depth-web)/2','0')})
for index in range(count):
    pos = index*pitch - span/2
    member = cq.Workplane("XY").box{ordered('length','depth','thickness')}.translate({ordered('0','0','pos')})
    result = result.union(member)
result = result.clean().translate({tuple(geometry['center'])})
"""


def evidence(views,rotation,geometry,deadline):
    """At most one vote per undirected axis, regardless of image density."""
    groups=axis_groups(views)
    direction=rotation[:,geometry['axes'][2]]
    rows=[]
    for group in groups:
        if time.monotonic()>=deadline:
            return dict(status='budget')
        i=max(group,key=lambda j:views[j].v.get('confidence',1.))
        item=measure_period(views[i],direction)
        if item:
            rows.append(dict(view=i,**item))
    if not rows:
        return dict(status='no_period')
    # Consensus over independent counts and physical pitch, not pixel count.
    clusters=[[x for x in rows if x['count']==y['count'] and abs(x['pitch']/y['pitch']-1)<.13]
              for y in rows]
    best=max(clusters,key=len)
    report=dict(status='inconclusive',measured=rows,original=geometry['count'])
    if len(best)<2 or len(best)*2<=len(rows):
        return report
    n=best[0]['count']
    report.update(status='consistent' if n==geometry['count'] else 'contradiction',
                  count=n,pitch=float(np.median([x['pitch'] for x in best])),
                  supporting_views=[x['view'] for x in best])
    return report


def envelope(frame,rotation,p,span,thickness,web):
    """Fit observed support widths of the union, including recessed end members."""
    from scipy.optimize import least_squares
    M=[];width=[];weight=[]
    a,b,c=p['axes']
    for v,w in zip(frame.views,frame.weights):
        u,t,_=basis(v.v['front'])
        with Image.open(v.v['mask']) as mask:
            y,x=np.where(np.asarray(mask.convert('L'))>127)
        M.extend([abs(u@rotation),abs(t@rotation)])
        k=2*v.v.get('parallel_scale',.55)
        width.extend([k*(np.ptp(x)+1)/mask.width,k*(np.ptp(y)+1)/mask.height])
        weight.extend([w,w])
    M=np.array(M)
    start=np.array(p['extent'])/max(p['extent'])
    if np.linalg.matrix_rank(M)<3:
        return None
    def residual(d):
        # Support is attained on either the backing or the outermost member.
        recess=np.minimum((d[b]-web)*M[:,b],(d[c]-span-thickness)*.5*M[:,c])
        return np.r_[np.sqrt(weight)*(M@d-recess-width),3*(max(d)-1)]
    lo=start*.68;hi=np.minimum(1.04,start*1.4)
    lo[c]=max(lo[c],span+thickness)
    if (lo>=hi).any() or lo[b]<web:
        return None
    return least_squares(residual,np.clip(start,lo,hi),bounds=(lo,hi),max_nfev=15).x


def proxy(p,n,d,wall,span,thickness):
    """Closed box surfaces for fast z-buffer screening only, never for export."""
    from itertools import product
    a,b,c=p['axes']
    vertices=np.array(list(product([-.5,.5],repeat=3)))
    faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    idx=np.array(faces)[:,[0,1,2,0,2,3]].reshape(-1,3)
    sizes=np.tile(d,(n+1,1));centers=np.zeros_like(sizes)
    sizes[0,b]=wall;centers[0,b]=p['side']*(d[b]-wall)/2
    sizes[1:,c]=thickness;centers[1:,c]=np.linspace(-span/2,span/2,n)
    return (sizes[:,None]*vertices+centers[:,None])[:,idx].reshape(-1,3,3)


def stable_count(rows,weights,groups):
    """Re-rank the fixed candidate bank without one whole projection axis."""
    def winner(w):
        return min(rows,key=lambda k:np.average(rows[k]['scores'],weights=w))
    choice=winner(weights)
    leave=[]
    for group in groups:
        w=np.array(weights,float);w[group]=0
        if w.sum()>0:
            leave.append(int(winner(w)))
    return choice,leave,len(leave)>=2 and all(n==choice for n in leave)


def search(frame,shape,anchor,deadline):
    """Equal shape grid for each supported count. Incomplete grids never win."""
    from direct12 import ParametricCAD,mesh,fit_gate
    from analysis13 import certified_equal
    p=pattern_geometry(shape)
    if p is None:
        return None,dict(status='no_supported_pattern')
    ev=evidence(frame.views,anchor,p,deadline)
    if ev['status']!='contradiction':
        return None,ev
    build=lambda k,d,wall,span,t:ParametricCAD(program(p,k,d,wall,span,t))
    twin=build(p['count'],p['extent'],p['wall'],p['span'],p['thickness'])
    if not certified_equal(shape,twin.initial):
        return None,dict(ev,decision='uncertified_parameterization')
    n=ev['count'];counts=sorted({p['count'],n-1,n,n+1})
    scale=max(p['extent'])
    span=ev['pitch']*(n-1)
    web=p['wall']/scale
    groups=axis_groups(frame.views)
    rows={};trials=0
    # Profile the same physical span under each integer hypothesis.
    for fraction in (.15,.30,.45,.60,.75):
        t=ev['pitch']*fraction
        if t>=span/(max(counts)-1):
            continue
        dims=envelope(frame,anchor,p,span,t,web)
        if dims is None:
            continue
        for k in counts:
            if time.monotonic()>=deadline:
                return None,dict(ev,decision='incomplete_grid',trials=trials)
            sc=scores(frame.views,proxy(p,k,dims,web,span,t),anchor)
            trials+=1
            if k not in rows or frame.weights@sc < frame.weights@rows[k]['scores']:
                rows[k]=dict(scores=sc.tolist(),extent=dims.tolist(),thickness=t,web=web)
    # The support width can become observable once spacing is corrected.
    # Profile it around its original value with equal work for each count.
    for k,row in rows.items():
        base=np.asarray(row['scores'])
        for step in (-.35,.35):
            if time.monotonic()>=deadline:
                return None,dict(ev,decision='incomplete_grid',trials=trials)
            w=web*float(np.exp(step))
            d=envelope(frame,anchor,p,span,row['thickness'],w)
            if d is None:continue
            sc=scores(frame.views,proxy(p,k,d,w,span,row['thickness']),anchor)
            trials+=1
            if (axis_count(frame.views,np.flatnonzero(base-sc>.0005))>=2
                    and fit_gate(base,sc,weights=frame.weights,groups=frame.groups)
                    and frame.weights@sc < frame.weights@row['scores']):
                row.update(scores=sc.tolist(),extent=d.tolist(),web=w)
    if not rows:
        return None,dict(ev,decision='infeasible_envelope')
    # Rebuild and score each finalist with the same kernel as the incumbent.
    models={}
    for k,row in rows.items():
        if time.monotonic()>=deadline:
            return None,dict(ev,decision='incomplete_finalists',trials=trials)
        model=build(k,np.array(row['extent'])*scale,row['web']*scale,span*scale,row['thickness']*scale)
        tri=mesh(model.initial)
        row['scores']=scores(frame.views,tri,anchor).tolist()
        row['loss']=float(frame.weights@row['scores'])
        models[k]=(model,tri)
    choice,leave,stable=stable_count(rows,frame.weights,groups)
    sc=np.asarray(rows[choice]['scores'])
    gains=frame.scores-sc
    axes=axis_count(frame.views,np.flatnonzero(gains>.001))
    ok=(choice==n and stable and axes>=2 and time.monotonic()<deadline
        and rows[p['count']]['loss']-rows[n]['loss']>.001
        and fit_gate(frame.scores,sc,eps=.003,weights=frame.weights,groups=frame.groups))
    summary=dict(ev,decision='supported' if ok else 'ambiguous',trials=trials,finalists=rows,
                 choice=choice,leave_one_axis_out=leave,support_axes=axes)
    return (*models[choice],sc,anchor) if ok else None,summary

