"""Source-independent B-Rep observation analysis and exact inverse parameterization.
No reference CAD or ground-truth scorer is used. Face attribution is a visibility
diagnostic (a residual ray is not proof of the responsible design feature).
"""
from __future__ import annotations
import collections, math, json
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from OCP.BRepAdaptor import BRepAdaptor_Surface
import cadquery as cq
from direct12 import valid, topology, ParametricCAD, View, basis, dist, edge, mesh, normalized,face_mesh,render_evidence

def t3(v):
    return np.array(v.toTuple() if hasattr(v,'toTuple') else (v.X(),v.Y(),v.Z()),float)
def xyz(v):return tuple(float(x) for x in v)

def certified_equal(a,b,tol=1e-7):
    """Kernel Boolean symmetric difference + volume, not equality of bounding boxes."""
    valid(a);valid(b);v=max(a.Volume(),1e-8)
    if abs(a.Volume()-b.Volume())>tol*v:return False
    if topology(a)!=topology(b):return False
    try:return a.cut(b).Volume()+b.cut(a).Volume()<=tol*v
    except Exception:return False

def face_tris(face):return face_mesh(face)

def intrinsic(shape):
    valid(shape)
    faces=shape.Faces();edges=shape.Edges();out=[]
    for i,f in enumerate(faces):
        a=BRepAdaptor_Surface(f.wrapped)
        row=dict(id=i,surface=f.geomType(),area=float(f.Area()),center=xyz(t3(f.Center())),wire_count=len(f.Wires()),edge_count=len(f.Edges()))
        try:
            if row['surface']=='CYLINDER':
                c=a.Cylinder();row.update(radius=float(c.Radius()),axis=xyz(t3(c.Axis().Direction())),axis_point=xyz(t3(c.Location())))
            elif row['surface']=='SPHERE':
                c=a.Sphere();row.update(radius=float(c.Radius()),sphere_center=xyz(t3(c.Location())))
            elif row['surface']=='PLANE':
                c=a.Plane();row.update(plane_normal=xyz(t3(c.Axis().Direction())))
        except Exception:row['analytic_descriptor_unavailable']=True
        out.append(row)
    # Shared edge adjacency is geometric kernel identity, no semantics inferred.
    incidence=[]
    if len(faces)*len(edges)<=200_000:
        for f in faces:
            ee=f.Edges();incidence.append([j for j,e in enumerate(edges) if any(e.isSame(x) for x in ee)])
    bb=shape.BoundingBox()
    return dict(volume=float(shape.Volume()),bbox=[bb.xlen,bb.ylen,bb.zlen],faces=out,face_edge_incidence=incidence,topology=list(topology(shape)))

def raster_face_ids(shape,view,R,prepared=None,triangles=None):
    # Single attributed render. The compatibility entry never starts a second
    # raster when the caller already holds the identical candidate mesh.
    from direct12 import GeometryMesh
    if triangles is None:
        if prepared is None:triangles=mesh(shape)
        else:triangles=GeometryMesh(np.concatenate([t for t in prepared if len(t)]),np.concatenate([np.full(len(t),i,int) for i,t in enumerate(prepared) if len(t)]))
    ids=view.evaluate(triangles,R)['ids']
    if ids is None:raise ValueError('unattributed rendering mesh')
    return ids

def analyze(shape,items,R=None,*,split='fit',maxsize=128,view_cache=None,triangles=None):
    """Fixed analysis denominator: every valid body enters; invalid views logged.
    Missing silhouette rays are attributed only to nearby visible faces.
    This is evidence localization, not proof of which CAD operation was wrong.
    """
    R=np.eye(3) if R is None else np.asarray(R,float)
    data=intrinsic(shape);faces=data['faces'];triangles=mesh(shape) if triangles is None else triangles;view_cache={} if view_cache is None else view_cache;rows=[];agg=collections.defaultdict(lambda:dict(visible_views=0,visible_pixels=0,false_positive=0,nearby_missing=0,interior_mismatch=0))
    for i,item in enumerate(items):
        if item.get('split')!=split:continue
        try:
            view=view_cache.get(i)
            if view is None:view=View(item,maxsize=maxsize);view_cache[i]=view
            state=view.evaluate(triangles,R);ids=state['ids'];pred=state['mask'];m=view.mask
            if ids is None:raise ValueError('unattributed rendering mesh')
            if pred.shape!=m.shape:raise ValueError('mask shape mismatch')
            score,residual,pe=state['merit'],state['residual'],state['inner'];obs=view.inner
            fp=pred&~m;fn=m&~pred
            # Nearest *visible* surface in the image is only a local hint.
            dd,nearest=distance_transform_edt(~pred,return_indices=True)
            nearest_id=ids[nearest[0],nearest[1]]
            close=fn&(dd<=max(3,.06*min(m.shape)))&(nearest_id>=0)
            mismatch=(pe&(dist(obs)>2) if obs.any() else np.zeros_like(pe))|(obs&(dist(pe)>2) if pe.any() else obs)
            mismatch &= pred
            per=[]
            for f in np.unique(ids[pred]):
                f=int(f);mask=ids==f
                r=dict(face=f,visible_pixels=int(mask.sum()),false_positive=int((mask&fp).sum()),nearby_missing=int((close&(nearest_id==f)).sum()),interior_mismatch=int((mask&mismatch).sum()))
                for k in ('visible_pixels','false_positive','nearby_missing','interior_mismatch'):agg[f][k]+=r[k]
                agg[f]['visible_views']+=1;per.append(r)
            rows.append(dict(index=i,ok=True,score=float(score),residual_energy=float(residual@residual),depth_energy=float((state['depth_residual']**2).mean()),depth_status=view.depth_reason,silhouette_iou=float((pred&m).sum()/max((pred|m).sum(),1)),false_positive=int(fp.sum()),missing=int(fn.sum()),unassigned_missing=int((fn&~close).sum()),face_evidence=per))
        except Exception as exc:rows.append(dict(index=i,ok=False,reason=type(exc).__name__+': '+str(exc)[:180]))
    for f in faces:f['evidence']=agg[f['id']]
    ok=sum(r['ok'] for r in rows)
    return dict(analysis_entered=True,analysis_complete=bool(rows) and ok==len(rows),valid_views=ok,requested_views=len(rows),geometry=data,views=rows,
        note='face correspondence is visible image-space attribution; nearby missing pixels are hints, not proof of a missing feature; occluded faces not authorized')

def _named_code(kind,dims,center,axis=(0,0,1),hole=None,cuts=()):
    # Source is generated solely from the admitted initial B-Rep, not target.
    lines=['import cadquery as cq']
    if kind=='box':
        lines+=['width = '+repr(float(dims[0])),'length = '+repr(float(dims[1])),'height = '+repr(float(dims[2])),
                'result = cq.Workplane("XY").box(width,length,height).translate('+repr(xyz(center))+')']
    elif kind=='cylinder':
        lines+=['radius = '+repr(float(dims[0])),'height = '+repr(float(dims[1])),
                'result = cq.Solid.makeCylinder(radius,height,'+repr(xyz(center))+','+repr(xyz(axis))+')']
    elif kind=='sphere':
        lines+=['radius = '+repr(float(dims[0])),'result = cq.Solid.makeSphere(radius,'+repr(xyz(center))+')']
    for j,(radius,height,org,ax) in enumerate(cuts):
        lines += [f'hole_{j}_radius = {float(radius)!r}',f'hole_{j}_length = {float(height)!r}',
                  f'cutter_{j} = cq.Solid.makeCylinder(hole_{j}_radius,hole_{j}_length,{xyz(org)!r},{xyz(ax)!r})',
                  f'result = result.cut(cutter_{j})']
        # Workplane.cut accepts Shape; Shape.cut accepts Shape.
    return '\n'.join(lines)+'\n'

def _orthogonal_source(shape,info,tol):
    """Exact cell decomposition of a bounded orthogonal polyhedron.
    Occupancy is constant in each open cell of its boundary-plane arrangement.
    Greedy rectangular merging limits the CSG size; final Boolean certification
    is mandatory. No voxel approximation or target data is involved.
    """
    if not all(f['surface']=='PLANE' and 'plane_normal' in f for f in info['faces']):return None
    vv=np.array([t3(v.Center()) for v in shape.Vertices()])
    if not len(vv):return None
    coordinates=[[] for _ in range(3)]
    for face,desc in zip(shape.Faces(),info['faces']):
        n=np.array(desc['plane_normal']);axis=int(abs(n).argmax())
        if abs(n[axis])<1-1e-7:return None
        values=[t3(v.Center())[axis] for v in face.Vertices()]
        if not values or np.ptp(values)>tol:return None
        coordinates[axis].append(float(np.mean(values)))
    grid=[]
    for vals in coordinates:
        arr=[]
        for x in sorted(vals):
            if not arr or abs(x-arr[-1])>tol:arr.append(x)
        grid.append(np.array(arr))
    ns=tuple(len(x)-1 for x in grid)
    if min(ns)<1 or np.prod(ns)>512:return None
    occupancy=np.zeros(ns,bool)
    for i,j,k in np.ndindex(ns):
        center=[(grid[a][b]+grid[a][b+1])/2 for a,b in enumerate((i,j,k))]
        occupancy[i,j,k]=shape.isInside(cq.Vector(*center),tol*.1)
    left=occupancy.copy();boxes=[]
    while left.any():
        i,j,k=np.argwhere(left)[0];hi=[i+1,j+1,k+1];lo=[i,j,k]
        for axis in range(3):
            while hi[axis]<ns[axis]:
                sl=[slice(lo[a],hi[a]) for a in range(3)];sl[axis]=slice(hi[axis],hi[axis]+1)
                if not left[tuple(sl)].all():break
                hi[axis]+=1
        left[tuple(slice(lo[a],hi[a]) for a in range(3))]=False;boxes.append((lo,hi))
        if len(boxes)>48:return None
    if not boxes:return None
    lines=['import cadquery as cq']
    for a,arr in enumerate(grid):
        for b,v in enumerate(arr):lines.append(f'coord_{a}_{b} = {float(v)!r}')
    for i,(lo,hi) in enumerate(boxes):
        low=[f'coord_{a}_{lo[a]}' for a in range(3)];high=[f'coord_{a}_{hi[a]}' for a in range(3)]
        dims=[f'({b}-{a})' for a,b in zip(low,high)]
        lines.append(f'cell_{i} = cq.Workplane("XY").box({",".join(dims)},centered=(False,False,False)).translate(({",".join(low)}))')
        lines.append(f'result = cell_{i}' if i==0 else f'result = result.union(cell_{i})')
    lines.append('result = result.clean()')
    return '\n'.join(lines)+'\n'

def _coaxial_source(cyls,tol):
    """Reconstruct a finite stepped coaxial stock from analytic cylindrical spans."""
    if len(cyls)<2 or len(cyls)>24:return None
    first=cyls[0];a=np.asarray(first[3]);base=np.asarray(first[2])
    spans=[]
    for r,h,o,ax in cyls:
        if abs(a@ax)<1-1e-7:return None
        if np.linalg.norm((o-base)-a*((o-base)@a))>tol:return None
        z=(o-base)@a;z2=(o+h*ax-base)@a
        spans.append((float(r),float(min(z,z2)),float(max(z,z2))))
    breaks=[]
    for z in sorted([v for s in spans for v in s[1:]]):
        if not breaks or abs(z-breaks[-1])>tol:breaks.append(z)
    if len(breaks)>25:return None
    lines=['import cadquery as cq'];stocks=[];holes=[]
    for i,(lo,hi) in enumerate(zip(breaks[:-1],breaks[1:])):
        m=(lo+hi)/2;rs=sorted(set(r for r,z0,z1 in spans if z0-tol<m<z1+tol))
        if not rs:continue
        # At most outer+inner wall in each slab. More rings require explicit
        # alternating material semantics, not guessed from radii.
        if len(rs)>2:return None
        stocks.append((rs[-1],lo,hi))
        if len(rs)==2:holes.append((rs[0],lo,hi))
    if not stocks:return None
    for kind,segments in [('stock',stocks),('hole',holes)]:
        for i,(r,lo,hi) in enumerate(segments):
            origin=base+lo*a;lines.extend([f'{kind}_{i}_r = {r!r}',f'{kind}_{i}_h = {hi-lo!r}',
                f'{kind}_{i} = cq.Solid.makeCylinder({kind}_{i}_r,{kind}_{i}_h,{xyz(origin)!r},{xyz(a)!r})'])
            lines.append(f'result = {kind}_{i}' if kind=='stock' and i==0 else f'result = result.{"fuse" if kind=="stock" else "cut"}({kind}_{i})')
    lines.append('result = result.clean()')
    return '\n'.join(lines)+'\n'

def infer_exact(shape):
    """Conservative inverse CSG for boxes/axis cylinders/rings/bores and spheres.
    Admit only candidates reproducing the input B-Rep and topology at q=0.
    Unknown parts remain pose/analysis-only, never remeshed into a false CAD.
    """
    info=intrinsic(shape);faces=shape.Faces();bb=shape.BoundingBox();dims=np.array(info['bbox']);center=t3(bb.center)
    tol=max(float(dims.max())*1e-6,1e-7);pool=[];cyls=[]
    for f,x in zip(faces,info['faces']):
        if x['surface']=='CYLINDER' and 'radius' in x:
            ax=np.asarray(x['axis']);org=np.asarray(x['axis_point']);vv=face_tris(f).reshape(-1,3)
            if len(vv)==0:continue
            z=(vv-org)@ax;lo,hi=z.min(),z.max()
            if hi-lo>tol:
                c=(x['radius'],float(hi-lo),org+lo*ax,ax)
                if not any(abs(c[0]-b[0])<tol and abs(c[1]-b[1])<tol and np.linalg.norm(c[2]-b[2])<tol and np.linalg.norm(c[3]-b[3])<1e-6 for b in cyls):cyls.append(c)
    # For a box whose remaining surfaces are planes and cylindrical walls,
    # the single box approximation and box with all possible bore walls are
    # both independently certified by exact Boolean equivalence.
    if all(f['surface'] in ('PLANE','CYLINDER') for f in info['faces']):
        pool.append(('box',_named_code('box',dims,center)))
        if cyls and len(cyls)<=16:pool.append(('box_with_cylindrical_cuts',_named_code('box',dims,center,cuts=cyls)))
    # Cylindrical stock candidate use outermost cylindrical wall(s). Distinct
    # profile steps need additional certified union reconstruction.
    if cyls:
        coax=_coaxial_source(cyls,tol)
        if coax:pool.append(('coaxial_stepped_csg',coax))
        for stock in sorted(cyls,key=lambda c:c[0],reverse=True)[:3]:
            r,h,o,a=stock
            pool.append(('cylinder',_named_code('cylinder',(r,h),o,a)))
            inside=[c for c in cyls if c is not stock and c[0]<r-tol]
            if inside and len(inside)<=16:pool.append(('cylinder_with_bores',_named_code('cylinder',(r,h),o,a,cuts=inside)))
    cell_code=_orthogonal_source(shape,info,tol)
    if cell_code:pool.append(('orthogonal_plane_arrangement',cell_code))
    if len(info['faces'])==1 and info['faces'][0]['surface']=='SPHERE':
        s=info['faces'][0]
        if 'sphere_center' in s:pool.append(('sphere',_named_code('sphere',(s['radius'],),s['sphere_center'])))
    tested=[]
    for name,code in pool:
        try:
            m=ParametricCAD(code)
            same=certified_equal(shape,m.initial)
            tested.append(dict(kind=name,equivalent=bool(same)))
            if same:return m,dict(status='exact_reparameterized',kind=name,candidates=tested)
        except Exception as exc:tested.append(dict(kind=name,equivalent=False,reason=type(exc).__name__))
    return None,dict(status='no_certified_parameterization',candidates=tested)

class FixedBRep:
    """Any valid admitted solid has pose/observation analysis even without code."""
    def __init__(self,shape):
        self.initial=valid(shape);self.q=np.zeros(0);self.fields=[];self.source=None
    def build(self,q):
        if len(q):raise ValueError('no certified shape parameters')
        return self.initial
    def graph(self,geometry=None):return dict(fields=[],brep=geometry if geometry is not None else intrinsic(self.initial),source_dependency_graph=[])

def admit(step=None,source=None):
    """Return certified parameter host or pose-only host; never silently substitute shape."""
    attempts=[];shape=None
    if step is not None:shape=valid(cq.importers.importStep(str(step)).val())
    if source is not None:
        try:
            m=ParametricCAD(source)
            if shape is not None and not certified_equal(shape,m.initial):raise ValueError('source STEP mismatch')
            if shape is None:shape=m.initial
            attempts.append(dict(stage='source_parameter_graph',parameter_count=len(m.fields)))
            if len(m.fields):return m,dict(status='source_parameterized',attempts=attempts)
        except Exception as exc:attempts.append(dict(stage='source_parameter_graph',reason=type(exc).__name__+': '+str(exc)[:180]))
        if shape is not None:
            # A frozen STEP is authoritative. A safe syntax repair may recover
            # its exact source, but only a kernel-certified equal shape is admitted.
            try:
                from cadquery_safe import deterministic_execution_repair
                repaired,repair=deterministic_execution_repair(source)
                m=ParametricCAD(repaired)
                if not certified_equal(shape,m.initial):raise ValueError('repaired source STEP mismatch')
                attempts.append(dict(stage='deterministic_execution_repair',**repair,step_equivalent=True))
                if m.fields:return m,dict(status='source_parameterized_after_execution_repair',attempts=attempts)
            except Exception as exc:
                attempts.append(dict(stage='deterministic_execution_repair',reason=type(exc).__name__+': '+str(exc)[:150]))
        if shape is None:
            # Interpreter can return valid geometry even if parameterization
            # replay/check fails. Only canonicalize explicit syntax conventions
            # when this original source fails; never substitute a provided STEP.
            from cadquery_safe import GeometryInterpreter,deterministic_execution_repair
            try:shape=valid(GeometryInterpreter().run(source))
            except Exception as original:
                repaired,repair=deterministic_execution_repair(source)
                attempts.append(dict(stage='deterministic_execution_repair',original_error=type(original).__name__,**repair))
                shape=valid(GeometryInterpreter().run(repaired))
                try:
                    m=ParametricCAD(repaired)
                    if not certified_equal(shape,m.initial):raise ValueError('repaired source replay mismatch')
                    if m.fields:return m,dict(status='source_parameterized_after_execution_repair',attempts=attempts)
                except Exception as exc:attempts.append(dict(stage='repaired_parameter_graph',reason=type(exc).__name__+': '+str(exc)[:150]))
    if shape is None:raise ValueError('No valid initial solid')
    try:m,info=infer_exact(shape)
    except Exception as exc:m=None;info=dict(status='inverse_geometry_unavailable',reason=type(exc).__name__+': '+str(exc)[:180])
    attempts.append(dict(stage='inverse_brep',**info))
    if m is not None:return m,dict(status='exact_reparameterized',attempts=attempts)
    return FixedBRep(shape),dict(status='pose_and_analysis_only',attempts=attempts)

def legacy_plan_source(plan,*,shape=None,return_model=False):
    """Convert original ordered GEAR features to a common parameterized host.
    Detect certified stock-through and tangent slot dependencies. On any
    geometric mismatch retry unlinked replay, then leave the original STEP.
    """
    from solid09 import build
    shape=build(plan) if shape is None else shape
    def compile_plan(link):
        lines=['import cadquery as cq'];mapping={};aliases={}
        def var(i,k):return f'f{i}_{k}'
        # Through cutters stay attached to the two stock planes by preserving
        # the measured (nonnegative) overrun; no blind hole is reclassified.
        if link and plan[0]['op']=='box':
            b=plan[0]['p'];tol=max(b['w'],b['l'],b['h'])*1e-8
            for i,f in enumerate(plan[1:],1):
                p=f['p']
                if f['op'] in ('cut_box','cut_cylinder') and f.get('axis','z')=='z' and p['z']<=b['z']+tol and p['z']+p['h']>=b['z']+b['h']-tol:
                    lo=b['z']-p['z'];hi=p['z']+p['h']-(b['z']+b['h'])
                    aliases[(i,'z')]=(f'{var(0,"z")}-{lo!r}',var(0,'z'))
                    aliases[(i,'h')]=(f'{var(0,"h")}+{lo+hi!r}',var(0,'h'))
            # A rectangular slot with exactly tangent two end cuts: link
            # diameter to core width and end centers to core length/center.
            # General condition, not sample-name matching.
            for i,f in enumerate(plan[1:],1):
                if f['op']!='cut_box':continue
                p=f['p'];long='x' if p['w']>=p['l'] else 'y';short='y' if long=='x' else 'x';dlong='w' if long=='x' else 'l';dshort='l' if long=='x' else 'w'
                ends={}
                for j,g in enumerate(plan[i+1:],i+1):
                    if g['op']!='cut_cylinder' or g.get('axis','z')!='z':continue
                    a=g['p'];offset=a[long]-p[long]
                    if abs(a['r']-p[dshort]/2)<=tol and abs(a[short]-p[short])<=tol and abs(abs(offset)-p[dlong]/2)<=tol and abs(a['z']-p['z'])<=tol and abs(a['h']-p['h'])<=tol:
                        ends.setdefault(1 if offset>0 else -1,[]).append(j)
                if set(ends)!={-1,1} or any(len(v)!=1 for v in ends.values()):continue
                for sign,((j),) in ends.items():
                    aliases[(j,'r')]=(f'{var(i,dshort)}/2',var(i,dshort))
                    aliases[(j,long)]=(f'{var(i,long)}+({sign})*{var(i,dlong)}/2',[var(i,long),var(i,dlong)])
                    aliases[(j,short)]=(var(i,short),var(i,short))
                    # End depths share the rectangular core; alias its
                    # parent directly if stock dependency already exists.
                    for k in ('z','h'):aliases[(j,k)]=(var(i,k),aliases.get((i,k),(None,var(i,k)))[1])
        for i,f in enumerate(plan):
            p=f['p'];v=lambda k:var(i,k)
            for k,a in p.items():
                if type(a) not in (float,int) or not math.isfinite(a) or abs(a)>1e8 or not k.isidentifier():raise ValueError('invalid legacy field')
                expr,parent=aliases.get((i,k),(repr(a),v(k)))
                lines.append(f'{v(k)} = {expr}');mapping[f"{f['id']}.{k}"]=parent
            xyzs=f'({v("x")},{v("y")},{v("z")})'
            op=f['op']
            if op in ('box','add_box','cut_box'):
                code=f'cq.Workplane("XY",origin={xyzs}).box({v("w")},{v("l")},{v("h")},centered=(True,True,False)).val()'
            elif op in ('cylinder','add_cylinder','cut_cylinder'):
                direction={'x':(1,0,0),'y':(0,1,0),'z':(0,0,1)}[f.get('axis','z')]
                code=f'cq.Solid.makeCylinder({v("r")},{v("h")},{xyzs},{direction!r})'
            else:raise ValueError('unknown legacy operation')
            lines.append(f'part_{i} = '+code)
            lines.append(f'result = part_{i}' if i==0 else f'result = result.{"cut" if op.startswith("cut_") else "fuse"}(part_{i})')
        code='\n'.join(lines)+'\n'
        candidate=ParametricCAD(code)
        if not certified_equal(shape,candidate.initial):raise ValueError('legacy plan replay differs from admitted geometry')
        return code,mapping,candidate if return_model else shape
    try:return compile_plan(True)
    except (ValueError,RuntimeError):return compile_plan(False)

class FaceTracker:
    """Conservative feature identity transfer for accepted CAD states only.
    Local face IDs are not stable across kernel replay. Match normalized
    analytic descriptors by a one-to-one assignment; reject ambiguous matches.
    No guarantee of a persistent semantic CAD face across topology changes."""
    def __init__(self,shape,geometry=None):
        self.desc=self.descriptors(shape,geometry)
        self.next_id=len(self.desc)
        self.current={i:dict(id=f'F{i:04d}',stable=True,cost=0.,history_groups=0) for i in range(len(self.desc))}
        self.initial={i:dict(x) for i,x in self.current.items()};self.events=[];self.memory={}
    @staticmethod
    def descriptors(shape,geometry=None):
        if geometry is None:
            rows=[]
            for f in shape.Faces():
                d=dict(surface=f.geomType(),area=f.Area(),center=xyz(t3(f.Center())),wire_count=len(f.Wires()),edge_count=len(f.Edges()))
                a=BRepAdaptor_Surface(f.wrapped)
                if d['surface']=='CYLINDER':
                    cy=a.Cylinder();d.update(radius=cy.Radius(),axis=xyz(t3(cy.Axis().Direction())))
                elif d['surface']=='PLANE':d['plane_normal']=xyz(t3(a.Plane().Axis().Direction()))
                elif d['surface']=='SPHERE':d['radius']=float(a.Sphere().Radius())
                rows.append(d)
            g=dict(faces=rows)
        else:g=geometry
        bb=shape.BoundingBox();c=t3(bb.center);size=max(bb.xlen,bb.ylen,bb.zlen,1e-9)
        rows=[]
        for f in g['faces']:
            center=(np.asarray(f['center'],float)-c)/size
            direction=np.asarray(f.get('axis',f.get('plane_normal',[0,0,0])),float)
            rows.append(dict(surface=f['surface'],center=center,area=max(float(f['area'])/size**2,1e-12),wires=f['wire_count'],edges=f['edge_count'],direction=direction,radius=float(f.get('radius',0.))/size))
        return rows
    @staticmethod
    def match(old,new,max_cost=.38,margin=.035):
        from scipy.optimize import linear_sum_assignment
        if not old or not new or len(old)*len(new)>250_000:return {}
        C=np.full((len(old),len(new)),1e4)
        for i,a in enumerate(old):
            for j,b in enumerate(new):
                if a['surface']!=b['surface'] or a['wires']!=b['wires'] or a['edges']!=b['edges']:continue
                u,v=a['direction'],b['direction'];orient=1-abs(float(u@v))/(np.linalg.norm(u)*np.linalg.norm(v)) if np.linalg.norm(u)*np.linalg.norm(v)>1e-9 else 0.
                C[i,j]=1.4*np.linalg.norm(a['center']-b['center'])+.12*abs(np.log(a['area']/b['area']))+.35*max(0.,orient)+.5*abs(a['radius']-b['radius'])
        ii,jj=linear_sum_assignment(C);matches={}
        for i,j in zip(ii,jj):
            val=float(C[i,j])
            if val>max_cost:continue
            row=np.delete(C[i],j);col=np.delete(C[:,j],i)
            second=min(float(row.min()) if len(row) else 1e4,float(col.min()) if len(col) else 1e4)
            if second-val<margin:continue
            matches[int(j)]=(int(i),val)
        return matches
    def update(self,shape):
        new=self.descriptors(shape);matches=self.match(self.desc,new);current={}
        for j in range(len(new)):
            if j in matches:
                i,cost=matches[j];prior=self.current[i];tid=prior['id']
                current[j]=dict(id=tid,stable=True,cost=cost,history_groups=self.memory.get(tid,0))
            else:
                tid=f'F{self.next_id:04d}';self.next_id+=1
                current[j]=dict(id=tid,stable=False,cost=None,history_groups=0)
        self.events.append(dict(old_faces=len(self.desc),new_faces=len(new),matched=len(matches),unresolved=len(new)-len(matches)))
        self.desc=new;self.current=current
    def invalidate(self,shape):
        old=len(self.current);self.desc=[];self.current={}
        for i in range(len(shape.Faces())):
            self.current[i]=dict(id=f'F{self.next_id:04d}',stable=False,cost=None,history_groups=0);self.next_id+=1
        self.events.append(dict(old_faces=old,new_faces=len(self.current),matched=0,unresolved=len(self.current)))
    def observe(self,frame):
        # Memory has no unobserved-face completion. Only current visible
        # intersection over independent groups can reinforce correspondence.
        for j,e in self.current.items():
            if e['stable'] and j in frame.error_faces:
                self.memory[e['id']]=max(self.memory.get(e['id'],0),len(frame.error_faces[j]))
                e['history_groups']=self.memory[e['id']]
    def snapshot(self):return {i:dict(x) for i,x in self.current.items()}
