"""Native generator-independent CadQuery parameter host (GEAR 1.2 research preview).
All execution goes through the geometry-only interpreter; numeric edits are AST
substitutions, not code generation. Observations never include reference STEP.
"""
from __future__ import annotations
import ast, copy, itertools, json, math, collections, re, base64, time, hashlib, os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from cadquery_safe import GeometryInterpreter, Unsupported
from view_geometry import basis, edge, dist

def face_mesh(face):
    bb=face.BoundingBox();scale=max(bb.xlen,bb.ylen,bb.zlen)
    v,f=face.copy(mesh=False).tessellate(max(1e-5,scale/420),.24)
    return np.array([x.toTuple() for x in v])[np.array(f,int)] if len(f) else np.empty((0,3,3),float)

class GeometryMesh(np.ndarray):
    """Immutable attributed triangles, no hidden cache keyed only by object id."""
    def __new__(cls,triangles,face_ids):
        obj=np.array(triangles,dtype=float,order='C',copy=True).view(cls)
        obj.face_ids=np.array(face_ids,dtype=np.int32,copy=True)
        if len(obj.face_ids)!=len(obj):raise ValueError('face label count mismatch')
        obj.face_ids.setflags(write=False);obj.setflags(write=False)
        obj.content_digest=hashlib.blake2b(np.asarray(obj).tobytes()+obj.face_ids.tobytes(),digest_size=16).digest()
        obj._posed_cache=collections.OrderedDict()
        return obj
    def __array_finalize__(self,obj):
        # An arithmetic/slicing result is no longer the original attributed mesh.
        self.face_ids=None;self.content_digest=None;self._posed_cache=None

def posed_triangles(tris,R,orthographic=False):
    """Reuse the camera-independent pose transform across all views.
    The original attributed mesh is immutable; arbitrary mutable arrays
    never enter this cache. Two poses per mesh bound retained memory.
    """
    cache=getattr(tris,'_posed_cache',None)
    R=np.asarray(R,float)
    key=(bool(orthographic),R.tobytes())
    if cache is not None and key in cache and not tris.flags.writeable:
        cache.move_to_end(key);return cache[key]
    a=np.asarray(tris)@R.T
    if orthographic:a=normalized(a)
    if cache is not None and not tris.flags.writeable:
        a.setflags(write=False);cache[key]=a
        while len(cache)>2:cache.popitem(last=False)
    return a

def mesh(body):
    groups=[face_mesh(f) for f in body.Faces()]
    non=[g for g in groups if len(g)]
    if not non:raise ValueError('empty rendering mesh')
    return GeometryMesh(np.concatenate(non),np.concatenate([np.full(len(g),i,int) for i,g in enumerate(groups) if len(g)]))

# Only length arguments explicitly understood here. Counts, axes, angles,
# selectors and boolean flags cannot become mutable literals by accident.
DIMENSIONS={
    'box': (0,1,2), 'cylinder': (0,1), 'sphere':(0,), 'circle':(0,),
    'twistExtrude':(0,), 'ellipse':(0,1), 'rect':(0,1), 'extrude':(0,), 'hole':(0,1),
    'cboreHole':(0,1,2,3), 'cskHole':(0,1,3), 'cutBlind':(0,),
    'fillet':(0,), 'chamfer':(0,1), 'shell':(0,), 'slot2D':(0,1),
    'makeBox':(0,1,2),'makeCylinder':(0,1),'makeCone':(0,1,2),
    'makeSphere':(0,), 'makeTorus':(0,1), 'moveTo':(0,1),
    'center':(0,1), 'lineTo':(0,1)
}
KEYS={'length','width','height','radius','radius1','radius2','diameter','depth',
      'distance','xLen','yLen','zLen','cboreDiameter','cboreDepth','cskDiameter','thickness'}
def names(n):return {x.id for x in ast.walk(n) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}
def key(n):return (n.lineno,n.col_offset)
def scalar(n):
    if isinstance(n,ast.Constant) and type(n.value) in (int,float):return float(n.value)
    if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)) and isinstance(n.operand,ast.Constant) and type(n.operand.value) in (int,float):
        return float(n.operand.value)*(-1 if isinstance(n.op,ast.USub) else 1)
    return None
def transitive(s,defs):
    s=set(s)
    while True:
        n=s|set().union(*(defs.get(x,set()) for x in s))
        if n==s:return s
        s=n

def topology(shape):
    # Conservative kernel signature, not a mathematical proof of homotopy.
    faces=shape.Faces()
    return (len(shape.Solids()),len(shape.Shells()),len(shape.Vertices()),
        len(shape.Edges()),tuple(sorted(collections.Counter((f.geomType(),len(f.Wires()),len(f.Edges())) for f in faces).items())))
def valid(shape):
    if not shape.isValid() or len(shape.Solids())!=1 or not math.isfinite(shape.Volume()) or shape.Volume()<=1e-10:
        raise ValueError('Expected one valid positive-volume solid')
    return shape

class ParametricCAD:
    def __init__(self,source,max_fields=48):
        if len(source)>200_000:raise Unsupported('Source exceeds native parameter-host limit')
        self.source=source;self.tree=ast.parse(source)
        if sum(1 for _ in ast.walk(self.tree))>30000 or sum(isinstance(x,ast.Call) for x in ast.walk(self.tree))>512:
            raise Unsupported('Parameter graph size limit')
        defs={};assign={};counts=collections.Counter();self.kinds={}
        for n in ast.walk(self.tree):
            if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):counts[n.id]+=1
        for n in self.tree.body:
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                k=n.targets[0].id;defs[k]=names(n.value)
                if scalar(n.value) is not None and counts[k]==1:assign[k]=n.value
        # Conservative may-depend edges for coordinate lists assembled across
        # loops. Keep topology counts and angle inputs separate from lengths.
        for node in ast.walk(self.tree):
            if isinstance(node,(ast.For,ast.comprehension)):
                for target in ast.walk(node.target):
                    if isinstance(target,ast.Name):defs.setdefault(target.id,set()).update(names(node.iter))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('append','extend') and isinstance(node.func.value,ast.Name):
                defs.setdefault(node.func.value.id,set()).update(names(node)-{node.func.value.id})
            if isinstance(node,ast.Assign):
                for target in node.targets:
                    if isinstance(target,ast.Name):defs.setdefault(target.id,set()).update(names(node.value)-{target.id})
            if isinstance(node,ast.FunctionDef):
                defs.setdefault(node.name,set()).update(names(node)-{a.arg for a in node.args.args})
        # Interprocedural dimension discovery for restricted helper functions.
        # Positional arguments inherit the formal role only when used in a
        # known length expression, not control flow, array counts or angles.
        helper_slots={}
        for fn in (x for x in self.tree.body if isinstance(x,ast.FunctionDef)):
            formal=[a.arg for a in fn.args.args];local={};dimension=set();discrete=set()
            for n in ast.walk(fn):
                if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):local[n.targets[0].id]=names(n.value)
                if isinstance(n,(ast.If,ast.IfExp,ast.While)):discrete|=names(n.test)
                if isinstance(n,(ast.For,ast.comprehension)):discrete|=names(n.iter)
                if isinstance(n,ast.Call):
                    method=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
                    if method in DIMENSIONS:dimension|=set().union(*(names(n.args[i]) for i in DIMENSIONS[method] if i<len(n.args)))
                    if method in ('range','rarray','polarArray','polygon','rotate','revolve','faces','edges'):discrete|=set().union(*(names(x) for x in n.args))
            allow=transitive(dimension,local)-transitive(discrete,local)
            helper_slots[fn.name]=([i for i,k in enumerate(formal) if k in allow],set(formal)&allow)
        # Names in any discrete/control context are locked together with dependencies.
        control=set();uses=set();features=[];literals=[];coordinate_names=set();coordinate_sites=set()
        for n in ast.walk(self.tree):
            if isinstance(n,(ast.If,ast.IfExp,ast.While)) and not (isinstance(n.test,ast.Compare) and all(isinstance(op,(ast.Is,ast.IsNot)) for op in n.test.ops)):
                control|=names(n.test)
            if isinstance(n,(ast.For,ast.comprehension)) and isinstance(n.iter,ast.Call):control|=names(n.iter)
            if isinstance(n,ast.Subscript):control|=names(n.slice)
            if not isinstance(n,ast.Call):continue
            method=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
            if method in ('range','rarray','polarArray','polygon','regularPolygon','revolve','rotate','transformed','faces','edges','vertices','workplane','mirror','mirrorAboutPlane','translate','pushPoints','scale'):
                control|=set().union(*(names(x) for x in n.args),*(names(k.value) for k in n.keywords)) if method in ('range','rarray','polarArray','polygon','regularPolygon','faces','edges','vertices','mirror','mirrorAboutPlane','rotate','revolve') else set()
            if method=='twistExtrude' and len(n.args)>1:control|=names(n.args[1])
            if method in ('radians','degrees'):control|=names(n)
            if method in ('makePolygon','makeLoft','Vector','threePointArc','spline','makeLine'):
                coordinate_names|=transitive(names(n),defs)
            # Explicit translation, sketch positions and workplane offset
            # are continuous coordinates, not discrete orientation controls.
            coord=[]
            def flatten_coord(a):
                if isinstance(a,(ast.Tuple,ast.List)):
                    for x in a.elts:yield from flatten_coord(x)
                else:yield a
            if method in ('translate','pushPoints','polyline','moveTo','lineTo','center','move','line','hLine','vLine'):
                for a in n.args:coord.extend(flatten_coord(a))
            # OCC factory position is separate from direction; preserve axes.
            origin_index={'makeCylinder':2,'makeBox':3,'makeSphere':1,'makeCone':3,'makeTorus':2}.get(method)
            if origin_index is not None and origin_index<len(n.args):
                coord.extend(flatten_coord(n.args[origin_index]))
                for a in n.args[origin_index+1:]:control|=names(a)
            if method=='Workplane':
                for k in n.keywords:
                    if k.arg=='origin':coord.extend(flatten_coord(k.value))
            if method=='workplane':
                coord.extend(k.value for k in n.keywords if k.arg=='offset')
                for k in n.keywords:
                    if k.arg!='offset':control|=names(k.value)
            for a in coord:
                coordinate_names|=transitive(names(a),defs)
                if scalar(a) is not None:coordinate_sites.add(key(a));literals.append((a,method))
            if method not in DIMENSIONS and method not in helper_slots:continue
            slots,keywords=helper_slots.get(method,(DIMENSIONS.get(method,()),KEYS)) if isinstance(n.func,ast.Name) else (DIMENSIONS.get(method,()),KEYS)
            args=[n.args[i] for i in slots if i<len(n.args)]
            args += [k.value for k in n.keywords if k.arg in keywords]
            deps=transitive(set().union(*(names(v) for v in args)),defs)
            uses|=deps
            ids=[]
            for a in args:
                v=scalar(a)
                if v is not None and abs(v)>1e-8:literals.append((a,method));ids.append(key(a))
            features.append(dict(method=method,line=n.lineno,dependencies=sorted(deps),literal_sites=ids))
        # A literal sketch stored separately from its polyline call has no
        # named dimensions. Tie only adjacent equal coordinates (horizontal/
        # vertical edge) in a single-use profile. Do not link unrelated parts.
        self.linked_sites={};profile_owner={}
        loads=collections.Counter(x.id for x in ast.walk(self.tree) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load))
        profiles={x.targets[0].id:x.value for x in self.tree.body if isinstance(x,ast.Assign) and len(x.targets)==1
                  and isinstance(x.targets[0],ast.Name) and isinstance(x.value,(ast.Tuple,ast.List))}
        for call in ast.walk(self.tree):
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='polyline'
                    and len(call.args)==1 and isinstance(call.args[0],ast.Name)):continue
            owner=call.args[0].id
            if owner not in profiles or loads[owner]!=1:continue
            points=profiles[owner].elts
            if not 3<=len(points)<=128 or not all(isinstance(t,(ast.List,ast.Tuple)) and len(t.elts)==2
                    and all(scalar(u) is not None for u in t.elts) for t in points):continue
            for axis in (0,1):
                for value,group in itertools.groupby([pt.elts[axis] for pt in points],key=scalar):
                    seq=list(group)
                    if abs(value)<1e-8:continue
                    site=key(seq[0])
                    self.linked_sites[site]=[key(a) for a in seq]
                    coordinate_sites.add(site);profile_owner[site]=owner
                    literals.append((seq[0],'polyline'))
        dimension_names=uses.copy();uses|=coordinate_names
        control=transitive(control,defs)
        self.fields=[];seen=set()
        for name,n in assign.items():
            if name in uses and name not in control and (abs(scalar(n))>1e-8 or name in coordinate_names):
                self.fields.append((name,key(n),scalar(n)));seen.add(key(n))
                if name in coordinate_names and (name not in dimension_names or name.startswith('coord_') or scalar(n)==0):self.kinds[key(n)]='coordinate'
        # Literal sites inside repeat/control bodies are not promoted: named
        # inputs and repeated use of the same AST site maintain actual semantics.
        for n,method in literals:
            if key(n) not in seen:
                self.fields.append((f'{method}:{n.lineno}:{n.col_offset}',key(n),scalar(n)));seen.add(key(n))
                if key(n) in coordinate_sites:self.kinds[key(n)]='coordinate'
        self.discovered_field_count=len(self.fields)
        self.fields=sorted(self.fields,key=lambda x:(self.kinds.get(x[1])=='coordinate',x[1]))[:max_fields]
        self.features=features;self.locked=sorted(control & set(assign))
        ops={'union','cut','intersect','combine','add','fuse','translate','rotate','mirror','transformed','workplane','faces','edges','pushPoints','rarray','polarArray','revolve','sweep','loft','polyline','makePolygon','makeLoft','threePointArc','spline','slot2D','cutThruAll'}
        calls=[n for n in ast.walk(self.tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in (set(DIMENSIONS)|ops)]
        node_id=lambda n:f'{n.func.attr}:{n.func.end_lineno}:{n.func.end_col_offset}'
        self.dag=[]
        for n in calls:
            deps=set(names(n))
            immediate=[node_id(k) for k in calls if any(k is j for part in [n.func.value,*n.args,*[x.value for x in n.keywords]] for j in ast.walk(part))]
            referenced=transitive(deps,defs)
            self.dag.append(dict(id=node_id(n),operation=n.func.attr,upstream_calls=sorted(set(immediate)),
                named_inputs=sorted(referenced),parameter_ids=[f[0] for f in self.fields if f[0] in referenced or profile_owner.get(f[1]) in referenced or any(key(x)==f[1] for x in ast.walk(n) if hasattr(x,'lineno'))]))
        self.dag.sort(key=lambda x:x['id'])
        self.q=np.zeros(len(self.fields));self._dimension_limits={}
        self.initial=valid(GeometryInterpreter().run(source));self.sig=topology(self.initial)
        bb=self.initial.BoundingBox();self.characteristic=max(bb.xlen,bb.ylen,bb.zlen)
        same=self.build(self.q)
        diff=self.initial.cut(same).Volume()+same.cut(self.initial).Volume()
        self.replay_certificate=dict(symmetric_difference=float(diff),volume=float(self.initial.Volume()),
            relative_difference=float(diff/self.initial.Volume()),topology_equal=topology(same)==self.sig)
        if not math.isfinite(diff) or abs(diff)>1e-8*self.initial.Volume() or abs(same.Volume()-self.initial.Volume())>1e-8*self.initial.Volume() or topology(same)!=self.sig:
            raise ValueError('Parameterization failed exact initial replay')
        self._baseline_certified=True
    def code(self,q):
        q=np.asarray(q,float)
        if q.shape!=self.q.shape or not np.isfinite(q).all():raise ValueError('Dimension trust region exceeded')
        limits=np.array([.8 if self.kinds.get(k)=='coordinate' else self._dimension_limits.get(k,.8) for _,k,_ in self.fields])
        if np.any(abs(q)>limits+1e-12):raise ValueError('Dimension trust region exceeded')
        vals={k:(v+self.characteristic*.15*float(t) if self.kinds.get(k)=='coordinate' else v*math.exp(float(t))) for (_,k,v),t in zip(self.fields,q) if abs(t)>1e-14}
        vals={site:value for k,value in vals.items() for site in self.linked_sites.get(k,[k])}
        class Edit(ast.NodeTransformer):
            def visit_Constant(self,n):
                return ast.copy_location(ast.Constant(vals[key(n)]),n) if key(n) in vals else n
            def visit_UnaryOp(self,n):
                if key(n) in vals:return ast.copy_location(ast.Constant(vals[key(n)]),n)
                return self.generic_visit(n)
        return ast.unparse(Edit().visit(copy.deepcopy(self.tree)))
    def build(self,q):
        q=np.asarray(q,float)
        if getattr(self,'_baseline_certified',False) and q.shape==self.q.shape and np.all(q==0):return self.initial
        s=valid(GeometryInterpreter().run(self.code(q)))
        if topology(s)!=self.sig:raise ValueError('B-Rep topology signature changed')
        return s

    def originating_operations(self,name):
        by_id={d['id']:d for d in self.dag}
        matches=[d for d in self.dag if name in d['parameter_ids']]
        return [d['id'] for d in matches if not any(name in by_id.get(k,{}).get('parameter_ids',[]) for k in d['upstream_calls'])] or ([d['id'] for d in matches[:4]] if matches else [name])
    def graph(self,geometry=None):
        faces=self.initial.Faces();edges=self.initial.Edges()
        # Edge incidence supported by kernel identity; cap for very complex shapes.
        incidence=geometry.get('face_edge_incidence',[]) if geometry is not None else []
        if geometry is None and len(faces)*len(edges)<=100_000:
            for i,f in enumerate(faces):
                fe=f.Edges()
                incidence.append([j for j,e in enumerate(edges) if any(e.isSame(x) for x in fe)])
        return dict(replay_certificate=self.replay_certificate,fields=[dict(id=n,site=list(k),linked_sites=self.linked_sites.get(k,[k]),initial=v,kind=self.kinds.get(k,'dimension')) for n,k,v in self.fields],
                    discovered_field_count=self.discovered_field_count,locked_control=self.locked,feature_calls=self.features,source_dependency_graph=self.dag,
                    brep=dict(faces=[f.geomType() for f in faces],face_edges=incidence,
                              topology=list(self.sig)))

def rotations():
    for p in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            R=np.eye(3)[:,p]*np.array(signs)
            if np.linalg.det(R)>0:yield R

def normalized(tris):
    v=tris.reshape(-1,3);lo,hi=v.min(0),v.max(0);scale=(hi-lo).max()
    if scale<=1e-9:raise ValueError('degenerate shape')
    return (tris-(lo+hi)/2)/scale

def render_evidence(tris,view,triangle_faces=None,return_depth=False):
    """Shared visibility/z-buffer renderer for mask, shape edges and face IDs.
    Supports calibrated orthographic and pinhole cameras, same triangle order,
    coverage and occlusion. Triangle face labels are optional."""
    h,w=view['size'];orthographic=view.get('projection','pinhole')=='orthographic'
    if orthographic:
        u,v,d=basis(view['front']);scale=float(view.get('parallel_scale',.55))
        uv=np.stack([tris@u,tris@v],-1)*np.array([w,h])/(2*scale)+np.array([w,h])/2-.5
        # front is the ray from eye to target. The z-buffer keeps maxima.
        z=tris@d if view.get('legacy_ortho_depth',False) else -(tris@d)
        a=tris;light=d
    else:
        K=np.asarray(view['K'],float);R=np.asarray(view['R'],float);t=np.asarray(view['t'],float)
        a=tris@R.T+t
        if a[:,:,2].min()<=0:raise ValueError('Geometry behind calibrated camera')
        q=a@K.T;uv=q[:,:,:2]/q[:,:,2:];z=1/a[:,:,2];light=np.array([0,0,1.])
    buf=np.full((h,w),-np.inf);im=np.zeros((h,w),np.uint8);normal=np.zeros((h,w,3),np.float32)
    ids=np.full((h,w),-1,int) if triangle_faces is not None else None
    norm=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12);shade=abs(norm@light)
    # Batch bounding boxes; nearest hit then lowest triangle index, including
    # exact depth ties. Chunking bounds temporary memory on dense B-Reps.
    lo=np.maximum(np.floor(uv.min(1)).astype(int),0)
    hi=np.minimum(np.ceil(uv.max(1)).astype(int)+1,[w,h])
    width,height=np.maximum(hi-lo,0).T
    (ax,ay),(bx,by),(cx,cy)=uv.transpose(1,2,0)
    den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    count=np.where(abs(den)>=1e-12,width*height,0)
    ends=np.cumsum(count)
    flat=buf.ravel()
    for first in range(0,int(count.sum()),131072):
        pos=np.arange(first,min(first+131072,ends[-1]))
        t=np.searchsorted(ends,pos,side='right')
        off=pos-ends[t]+count[t]
        x=lo[t,0]+off%width[t]
        y=lo[t,1]+off//width[t]
        dx=x-cx[t];dy=y-cy[t]
        i=((by[t]-cy[t])*dx+(cx[t]-bx[t])*dy)/den[t]
        j=((cy[t]-ay[t])*dx+(ax[t]-cx[t])*dy)/den[t]
        k=1-i-j
        depth=i*z[t,0]+j*z[t,1]+k*z[t,2]
        pix=y*w+x
        hit=(i>=-1e-8)&(j>=-1e-8)&(k>=-1e-8)&(depth>flat[pix])
        if not hit.any():continue
        t,pix,depth=t[hit],pix[hit],depth[hit]
        np.maximum.at(flat,pix,depth)
        nearest=depth==flat[pix]
        pixels,first_hit=np.unique(pix[nearest],return_index=True)
        winners=t[nearest][first_hit]
        im.ravel()[pixels]=65+190*shade[winners]
        normal.reshape(-1,3)[pixels]=norm[winners]
        if ids is not None:ids.ravel()[pixels]=np.asarray(triangle_faces)[winners]
    fg=im>0;crease=np.zeros((h,w),bool)
    depth=np.where(fg,buf,0) if orthographic else np.divide(1.,buf,out=np.zeros_like(buf),where=fg)
    for sa,sb in [(np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])]:
        common=fg[sa]&fg[sb];delta=abs(np.sum(normal[sa]*normal[sb],axis=-1))<math.cos(math.radians(22))
        da,db=depth[sa],depth[sb]
        threshold=5*2*scale/max(h,w) if orthographic else 5*np.maximum(da,db)/max(1.,min(K[0,0],K[1,1]))
        crease[sa]|=common&(delta|(abs(da-db)>threshold))
    im[crease]=25
    return (im,ids,depth) if return_depth else (im,ids)

def ortho(tris,view):
    v=dict(view);v['projection']='orthographic'
    return render_evidence(tris,v)[0]

class View:
    """Fixed observation, immutable bounded render cache. Each candidate is
    rendered once per camera; all merit/residual/face/depth paths consume it."""
    def __init__(self,v,maxsize=128,cache_size=8):
        self.v=dict(v);rgb=Image.open(v['image']).convert('RGB');w,h=rgb.size
        self.original_size=max(w,h)
        m=Image.open(v['mask']).convert('L')
        if m.size!=(w,h):raise ValueError('mask mismatch')
        r=min(1,maxsize/max(w,h));nw,nh=max(8,round(w*r)),max(8,round(h*r))
        self.v.update(width=nw,height=nh,size=(nh,nw));self.cache_size=max(0,min(int(cache_size),16));self._cache=collections.OrderedDict();self.cache_hits=0;self.renders=0
        self.mask=np.asarray(m.resize((nw,nh),Image.Resampling.NEAREST))>127
        if not .01<self.mask.mean()<.95:raise ValueError('unreliable foreground')
        image=np.asarray(rgb.resize((nw,nh)));gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        e=cv2.Canny(gray,35,90)>0
        if self.v.get('projection')=='orthographic':
            ch=image.astype(np.int16);e|=((ch[:,:,0]>ch[:,:,1]+10)&(ch[:,:,0]>ch[:,:,2]+10))
        self.inner=e&cv2.erode(self.mask.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        self.outline=edge(self.mask);self.dt=dist(self.outline)
        self.depth_obs=None;self.depth_conf=None;self.depth_bias=None;self.depth_norm=1.;self.depth_weight=0.;self.depth_reason='not supplied'
        if v.get('projection','pinhole')!='orthographic':
            K=np.asarray(v['K'],float).copy();K[0]*=nw/w;K[1]*=nh/h;self.v['K']=K
            if v.get('depth_npz'):
                try:
                    with np.load(v['depth_npz'],allow_pickle=False) as z:
                        d=np.asarray(z['depth'],np.float32);c=np.asarray(z['confidence'],np.float32)
                    scale=float(v.get('depth_scale',1.))
                    if d.shape!=(h,w) or c.shape!=d.shape or not np.isfinite(scale) or scale<=0:raise ValueError('invalid depth registration')
                    d=cv2.resize(d,(nw,nh),interpolation=cv2.INTER_NEAREST)*scale;c=cv2.resize(c,(nw,nh),interpolation=cv2.INTER_NEAREST)
                    good=self.mask&np.isfinite(d)&(d>1e-8)&np.isfinite(c)&(c>0)
                    if good.sum()<max(32,.08*self.mask.sum()):raise ValueError('insufficient depth support')
                    # VGGT confidence is monotonic evidence, not a calibrated
                    # probability. Relative quantile weights, bounded influence.
                    if v.get('depth_source')=='metric':
                        confidence=np.clip(c,0,1)
                    else:
                        lo,hi=np.quantile(c[good],[.2,.9]);confidence=np.clip((c-lo)/max(hi-lo,1e-6),0,1) if hi-lo>1e-6 else np.ones_like(c)
                        confidence=.15+.85*confidence
                    self.depth_obs=np.where(good,d,0.);self.depth_conf=np.where(good,confidence,0.)
                    dl,dh=np.quantile(d[good],[.05,.95]);self.depth_norm=max(.045,float(np.log(max(dh,dl)/max(dl,1e-8))))
                    self.depth_weight=1.2*math.sqrt(self.mask.size/max(1,int(good.sum())))
                    self.depth_bias=0. if v.get('depth_source')=='metric' else None
                    self.depth_reason='metric' if v.get('depth_source')=='metric' else 'estimated_relative'
                except Exception as exc:self.depth_obs=None;self.depth_conf=None;self.depth_reason=type(exc).__name__+': '+str(exc)[:120]
        self._mask_filtered=cv2.GaussianBlur(self.mask.astype(np.float32),(5,5),1.)
        self._inner_filtered=cv2.GaussianBlur(self.inner.astype(np.float32),(9,9),1.8)
        self._inner_count=int(self.inner.sum());self._inner_dt=dist(self.inner) if self._inner_count>=5 else None
        self._edge_weight=min(3.,.65*math.sqrt(self.mask.size/max(20,9*self._inner_count))) if self._inner_count>=5 else 0.
    def _key(self,tris,R,v):
        label=getattr(tris,'face_ids',None);digest=getattr(tris,'content_digest',None)
        if digest is None:
            a=np.ascontiguousarray(tris,dtype=float);digest=hashlib.blake2b(a.tobytes()+(np.asarray(label).tobytes() if label is not None else b''),digest_size=16).digest()
        camera={k:np.asarray(v[k]).tolist() if k in v else None for k in ('size','K','R','t','front','parallel_scale','projection','legacy_ortho_depth')}
        return digest+hashlib.blake2b(np.asarray(R,dtype=float).tobytes()+json.dumps(camera,sort_keys=True).encode(),digest_size=16).digest()
    def evaluate(self,tris,R,override=None):
        v=self.v if override is None else override;key=self._key(tris,R,v)
        if key in self._cache:
            self.cache_hits+=1;self._cache.move_to_end(key);return self._cache[key]
        faces=getattr(tris,'face_ids',None)
        if faces is not None and len(faces)!=len(tris):faces=None
        a=posed_triangles(tris,R,v.get('projection','pinhole')=='orthographic')
        im,ids,depth=render_evidence(a,v,triangle_faces=faces,return_depth=True);self.renders+=1
        m=im>0;e=edge(m);inner=(cv2.Canny(im,35,90)>0)&cv2.erode(m.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        union=(m|self.mask).sum();iou=float((m&self.mask).sum()/max(union,1))
        p=min(self.mask.shape);outline=(self.dt[e].mean() if e.any() else p)+ (dist(e)[self.outline].mean() if self.outline.any() else p)
        interior=0.
        if self._inner_count>=5:
            interior=min(1.,(self._inner_dt[inner].mean()+dist(inner)[self.inner].mean())/(2*max(1.,.05*p))) if inner.sum()>=5 else 1.
        guard=float(1-iou+.25*outline/p+.15*interior)
        # Register the relative depth offset exactly once on the admitted
        # baseline, not independently for each candidate. This is a gauge
        # alignment, NOT estimation of absolute dimensions from VGGT.
        if self.depth_obs is not None and self.depth_bias is None:
            good=(self.depth_conf>0)&m&(depth>1e-8)
            if good.sum()>=32:self.depth_bias=float(np.median(np.log(depth[good]/self.depth_obs[good])))
            else:self.depth_reason='baseline depth overlap insufficient';self.depth_obs=None;self.depth_conf=None
        dres=np.zeros(m.shape,np.float32)
        if self.depth_obs is not None:
            good=(self.depth_conf>0)&m&(depth>1e-8)
            dres[good]=np.tanh((np.log(depth[good]/self.depth_obs[good])-float(self.depth_bias or 0))/self.depth_norm)*np.sqrt(self.depth_conf[good])
            missing=(self.depth_conf>0)&self.mask&~good
            dres[missing]=(1. if self.depth_reason=='metric' else .6)*np.sqrt(self.depth_conf[missing])
        residual=self.channels(m,inner,dres)
        state=dict(render=im,mask=m,inner=inner,ids=ids,depth=depth,depth_residual=dres,residual=residual,
                   silhouette_loss=float(1-iou+.25*outline/p),interior_loss=float(interior),
                   guard=guard,merit=float(.65*guard+.35*(residual@residual)))
        for item in state.values():
            if isinstance(item,np.ndarray):item.setflags(write=False)
        if self.cache_size:
            self._cache[key]=state
            while len(self._cache)>self.cache_size:self._cache.popitem(last=False)
        return state
    def predict(self,tris,R,override=None,return_edges=False):
        x=self.evaluate(tris,R,override)
        return (x['mask'],x['guard'],x['inner']) if return_edges else (x['mask'],x['guard'])
    def residual(self,tris,R,override=None):return self.evaluate(tris,R,override)['residual']
    def channels(self,m,inner,dres=None):
        f=lambda a:cv2.GaussianBlur(a.astype(np.float32),(5,5),1.)
        g=lambda a:cv2.GaussianBlur(a.astype(np.float32),(9,9),1.8)
        if dres is None:dres=np.zeros(m.shape)
        return np.concatenate([(f(m)-self._mask_filtered).ravel(),self._edge_weight*(g(inner)-self._inner_filtered).ravel(),self.depth_weight*np.asarray(dres).ravel()])/math.sqrt(m.size)
    def stats(self):
        return dict(renders=self.renders,cache_hits=self.cache_hits,cache_entries=len(self._cache),depth=self.depth_reason,
                    depth_valid_pixels=int((self.depth_conf>0).sum()) if self.depth_conf is not None else 0,
                    relative_depth_bias=self.depth_bias,depth_normalizer=self.depth_norm)


def fit_gate(before,after,eps=.001,delta=.01,weights=None,groups=None):
    gain=np.asarray(before)-np.asarray(after)
    average=float(np.average(gain,weights=weights))
    if gain.min()<-delta:return False
    if average>eps:return True
    # Dense observations: a local feature can improve in two genuinely
    # responsive groups while the remaining views are neutral. Keep a
    # positive global gain and a stricter per-view non-regression limit.
    # No relaxed acceptance in the original sparse-view protocol.
    if groups is None or len(groups)<=8:return False
    supported=[g for g in groups if np.max(gain[g])>eps and np.min(gain[g])>=-min(delta,.004)]
    return bool(len(supported)>=2 and gain.min()>=-min(delta,.004) and average>2*eps/len(groups))

def gate(before,after,audit_before,audit_after,eps=.001,delta=.01,weights=None,groups=None):
    return bool(fit_gate(before,after,eps,delta,weights=weights,groups=groups) and np.max(np.asarray(audit_after)-audit_before)<=delta and np.mean(audit_after)<=np.mean(audit_before)+eps)

def observable(J,nuisance,tol=.015):
    """Legacy mathematical test interface; share nuisance projection."""
    from observation13 import project_nuisance
    J,_,_=project_nuisance(J,nuisance)
    U,s,V=np.linalg.svd(J,full_matrices=False)
    keep=s>max(tol,(s[0]*.015 if len(s) else 0))
    return J,U[:,keep],s[keep],V[keep],s

def pose_geometry_difference(shape,A,B):
    """B-Rep symmetric difference in a common original scale; visible
    similarity alone is not a proof of physical rotational symmetry."""
    import cadquery as cq
    try:
        Q=np.asarray(A).T@np.asarray(B);w=Rotation.from_matrix(Q).as_rotvec();angle=np.linalg.norm(w)
        if angle<1e-8:return 0.
        c=shape.BoundingBox().center
        moved=shape.rotate(c,c+cq.Vector(*(w/angle)),math.degrees(angle))
        # Rotation about an arbitrary center only matters by translation;
        # use the actual bbox center, same as export.
        return float((shape.cut(moved).Volume()+moved.cut(shape).Volume())/max(shape.Volume(),1e-12))
    except Exception:return None

def solve_pose_hypotheses(model,fit,fit_items,groups,weights,tri,start,deadline,*,iterations,max_seconds):
    """Profile complementary and anchor hypotheses before applying any veto."""
    from observation13 import scores,transition_evidence,pose_change_authorized
    begin=time.monotonic()
    identity=np.eye(3)
    mean=lambda a:float(np.average(a,weights=weights))
    anchors=[g[0] for g in groups[:3]]
    def anchor_loss(x):
        return float(np.average(x['coarse'][anchors],weights=[
            sum(weights[j] for j in g) for g in groups[:3]]))
    rows=[]
    rotations_all=list(rotations())
    def row(i,R,sc):
        return dict(index=i,R=R,coarse=sc,scores=sc,q=model.q.copy(),tri=tri)
    original=next(row(i,R,start) for i,R in enumerate(rotations_all) if np.allclose(R,identity))
    rows.append(original)
    # Decisions at sweep boundaries, never discard the running best at timeout.
    for i,R in enumerate(rotations_all):
        if i==original['index']:continue
        if time.monotonic()>=deadline:break
        rows.append(row(i,R,scores(fit,tri,R)))
    ranked=sorted(rows,key=lambda x:mean(x['coarse']))
    prefix=sorted(rows,key=anchor_loss)
    retained=[original]
    for x in [prefix[0],ranked[0],*ranked]:
        # Similar projection signatures reduce redundant probes. This is not
        # a certificate of rotational symmetry or permission to rotate.
        if any(np.max(abs(y['coarse']-x['coarse']))<.002 for y in retained):continue
        if mean(x['coarse'])>mean(ranked[0]['coarse'])+.06 and x is not prefix[0]:continue
        retained.append(x)
        if len(retained)>=3:break
    sweep=time.monotonic()-begin
    # Optimize each basin on the complete fit set. CAD probes at the same
    # q are shared across rotations, independently of camera count.
    cache=collections.OrderedDict()
    profiles=[]
    if iterations and len(model.q) and len(retained)>1:
        queue=retained[1:]+retained[:1]
        for k,x in enumerate(queue):
            seconds=(deadline-time.monotonic())/(len(queue)-k)
            if seconds<1.:break
            t0=time.monotonic()
            try:
                q,_,r=refine(model,fit_items,trusted=True,iterations=min(2,iterations),
                    return_proposal=True,max_seconds=seconds,
                    view_cache=dict(enumerate(fit)),initial_mesh=tri,_pose_seed=x['R'],
                    _branch_probe=True,_samples=cache)
                if np.any(q!=model.q):
                    t=mesh(model.build(q))
                    sc=scores(fit,t,x['R'])
                    if mean(sc)<mean(x['scores']):x.update(q=q,tri=t,scores=sc)
                profiles.append(dict(index=x['index'],seconds=time.monotonic()-t0,
                    solver=r['numeric_solver_called'],stop=r['convergence_status']))
            except (ValueError,Unsupported,RuntimeError) as e:
                profiles.append(dict(index=x['index'],error=str(e)[:150]))
    ordered=sorted(retained,key=lambda x:mean(x['scores']))
    chosen=original
    decisions=[]
    ambiguous=len(rows)!=24
    for x in ordered:
        if x is original:break
        # Full comparison after profiling. Competing pose is tested at the
        # very same dimensions as the proposal, never on the validation set.
        diff=original['scores']-x['scores']
        evidence=transition_evidence(fit,groups,x['tri'],identity,x['tri'],x['R'],trusted=True)
        angle=float(np.degrees(np.linalg.norm(Rotation.from_matrix(x['R']).as_rotvec())))
        ok,reason=pose_change_authorized(evidence,angle,ambiguous=ambiguous)
        # A tentative basin can survive a silhouette conflict if local
        # evidence independently explains it. Final pose authorization at
        # the optimized shape is still mandatory and has no such exception.
        if not ok and reason=='contradictory_views' and not ambiguous:
            views=evidence['views']
            from observation13 import axis_count
            support=[i for i,v in enumerate(views) if v['edge_supported'] and v['merit_gain']>0]
            opposed=[v for v in views if v['status']=='opposes']
            if axis_count(fit,support)>=2 and all(v['edge_supported'] and v['merit_gain']>0 for v in opposed):
                ok=True;reason='provisional_local_consensus'
        gap=mean(diff)
        rivals=[y['index'] for y in retained if y is not x and
                mean(y['scores'])-mean(x['scores'])<max(.004,.04*mean(x['scores']))]
        if rivals:ok=False;reason='competing_profile'
        if not fit_gate(start,x['scores'],weights=weights,groups=groups):
            ok=False;reason='profile_not_consistent'
        decisions.append(dict(index=x['index'],accepted=bool(ok),reason=reason,
                              gap=gap,competing=rivals,evidence=evidence))
        if ok:
            chosen=x
            break
        ambiguous=True
    events=[dict(stage='orientation_search',evaluated=len(rows),planned=24,
        sweep_seconds=sweep,anchors=anchors,anchor_best=prefix[0]['index'],
        profiles=profiles,probe_used=any(p.get('solver') for p in profiles),
        coarse_hypotheses=[dict(index=x['index'],scores=x['coarse'].tolist(),rotation=x['R'].tolist()) for x in ranked],
        beam=[dict(index=x['index'],coarse_scores=x['coarse'].tolist(),profiled_scores=x['scores'].tolist(),
                   profiled_parameters=x['q'].tolist()) for x in retained]),
        dict(stage='orientation',accepted=chosen is not original,chosen_index=chosen['index'],
             ambiguous=ambiguous,decision=decisions)]
    return chosen['q'].copy(),chosen['R'].copy(),ambiguous,events


def profile_coordinate(model,q,R,frame,active,J,V,attrs,deadline,*,trusted,pose_ambiguous,visited=None):
    """Bounded approximate conditional profile. Probe actual CAD geometry;
    reoptimize companion directions ONLY inside the already authorized span.
    No audit or reference geometry accessed, no structural edits.
    """
    from observation13 import transition_evidence,profile_identifiability,scores
    from scipy.linalg import null_space
    if not active or not hasattr(model,'_dimension_limits'):return None,dict(reason='no_profile_coordinates')
    baseline=frame.scores;tri=frame.tris;w=frame.weights;groups=frame.groups
    mean=lambda a:float(np.average(a,weights=w))
    strength=[];visited=set() if visited is None else visited
    # Favor local, residual-aligned weak directions (including one-view
    # candidates). A derivative-free scan may discover a nonlinear response.
    for i,(j,a) in enumerate(zip(active,attrs)):
        kind=model.kinds.get(model.fields[j][1],'dimension')
        if kind=='coordinate':continue
        from observation13 import group_fraction
        ge=a.get('group_energy',[]);weak=sum(x>=group_fraction(len(groups)) for x in ge)<2
        local=a.get('local_evidence_any',a.get('local_evidence',0.))
        strength.append((model.fields[j][0] in visited,-(local+abs(a.get('total_gradient',0.)))* (2. if weak else 1.),i,j))
    if not strength:return None,dict(reason='no_dimension_for_profile')
    trials=[]
    for _,__,i,j in [x for x in sorted(strength) if not x[0]][:2]:
        if time.monotonic()>=deadline:break
        name,key,_=model.fields[j];visited.add(name);old_limit=model._dimension_limits.get(key,.8)
        # Allow exploratory wider dimension hypotheses after topology checks.
        # The normal solver retains .8 unless a supported profile commits.
        model._dimension_limits[key]=2.4
        B=np.empty((len(active),0))
        if len(V):
            C=null_space(np.asarray(V[:,i],float)[None,:]) if np.linalg.norm(V[:,i])>1e-9 else np.eye(len(V))
            B=V.T@C
        A=J@B if B.size else np.empty((len(frame.residual),0))
        # Solve only the local frozen linear profile of nuisance companions;
        # evaluate the reoptimized geometry exactly before accepting.
        def probe(offset):
            x=q.copy();x[j]+=offset
            if abs(x[j])>2.4:return None
            try:
                g=model.build(x);t=mesh(g);sc=scores(frame.views,t,R)
                if A.size:
                    rhs=frame.vector(t,R)
                    coeff=-np.linalg.solve(A.T@A+.025**2*np.eye(A.shape[1]),A.T@rhs)
                    comp=B@coeff;comp[i]=0.;comp*=min(1,.08/max(np.max(abs(comp)),1e-12))
                    y=x.copy();y[active]+=comp;y[j]=x[j]
                    try:
                        gy=model.build(y);ty=mesh(gy);sy=scores(frame.views,ty,R)
                        if fit_gate(sc,sy,eps=.0002,delta=.004,weights=w,groups=groups):x,g,t,sc=y,gy,ty,sy
                    except (ValueError,Unsupported,RuntimeError):pass
                return dict(offset=float(offset),cost=mean(sc),scores=sc,q=x,tri=t,geometry=g)
            except (ValueError,Unsupported,RuntimeError,np.linalg.LinAlgError):return None
        values=[dict(offset=0.,cost=mean(baseline),scores=baseline,q=q.copy(),tri=tri,geometry=frame.shape)]
        try:
            for d in (-.14,.14,-.32,.32,-.70,.70,-1.2,1.2):
                if time.monotonic()>=deadline:break
                a=probe(d)
                if a is not None:values.append(a)
            assessment=profile_identifiability(values)
            precise=[]
            if (assessment['status']=='ambiguous_minimum' and trusted and
                    all(v.original_size>128 and v.v.get('projection')=='orthographic' for v in frame.views)):
                # Check aliasing on the same fits, never audit. Accept only
                # a separated optimum in the same direction at native scale.
                high=[View(v.v,maxsize=256,cache_size=1) for v in frame.views]
                for x in values:
                    if time.monotonic()>=deadline:break
                    precise.append(dict(offset=x['offset'],cost=mean(scores(high,x['tri'],R))))
                if len(precise)==len(values):
                    refined=profile_identifiability(precise)
                    if refined['status']=='bounded_minimum' and refined['best']*assessment['best']>0:
                        assessment=dict(refined,disambiguated_at_source=True)
            rec=dict(field=name,source_profile=precise,coordinate_kind='log_dimension',conditional_rank=int(B.shape[1]),samples=[dict(offset=x['offset'],cost=x['cost']) for x in sorted(values,key=lambda x:x['offset'])],**assessment)
            best=None
            # Full-range profile estimates identifiability; bounded trust
            # step commits only after actual per-view support/contradiction.
            for x in sorted(values,key=lambda x:x['cost']):
                if abs(x['offset'])<1e-12 or abs(x['offset'])>.33 or assessment.get('best') is None or x['offset']*assessment['best']<=0:continue
                if not fit_gate(baseline,x['scores'],eps=.001,delta=.006,weights=w,groups=groups):continue
                evidence=transition_evidence(frame.views,groups,tri,R,x['tri'],R,trusted=trusted)
                if evidence['oppose_groups']:continue
                positive=[k for k,g in enumerate(groups) if any(baseline[l]-x['scores'][l]>.0008 for l in g)]
                multi=len(positive)>=2
                metric=bool(trusted and not pose_ambiguous and evidence['metric_groups'])
                # A single edge-bearing view may support an identified local
                # dimension only with a bracketed profile and strong local
                # spatial evidence; other views are neutral, not negative.
                isolated_edge=bool(trusted and not pose_ambiguous and assessment['status']=='bounded_minimum'
                     and len(positive)==1 and evidence['inner_groups'] and
                     all(z['status'] in ('not_sensitive','weak','supports') for z in evidence['views']))
                if assessment['status'] in ('bounded_minimum','direction_only') and (multi or metric or isolated_edge):
                    best=x;rec.update(authorized=True,accepted_offset=x['offset'],evidence=evidence,
                        authority='multi_view_finite' if multi else 'calibrated_metric_depth' if metric else 'bounded_single_view_edge')
                    break
            rec.setdefault('authorized',False);trials.append(rec)
            if best is not None:
                # Only the validated field extends its source trust interval.
                model._dimension_limits[key]=max(old_limit,abs(float(best['q'][j]))+.035)
                return best,dict(trials=trials,accepted=True)
        finally:
            if not trials or not trials[-1].get('authorized'):model._dimension_limits[key]=old_limit
    return None,dict(trials=trials,accepted=False,reason='no_identified_supported_profile')

def refine(model,items,*,pose=True,trusted=False,iterations=None,structural_candidate=None,preanalysis=None,echo_enabled=True,evidence_dir=None,return_proposal=False,max_seconds=180,structural_ai=False,structural_provider=None,view_cache=None,initial_mesh=None,_pose_seed=None,_branch_probe=False,_samples=None):
    from observation13 import EvidenceFrame,scores,transition_evidence,profile_identifiability,protected_feature_conflicts,pose_change_authorized
    from analysis13 import FaceTracker
    from observation13 import band_guard,band_evidence
    adaptive=iterations is None
    schedule=adaptive and not _branch_probe
    block_size=8
    costs=[];field_cost={}
    derivative_cache=collections.OrderedDict() if _samples is None else _samples
    def sample(offset):
        k=offset.tobytes()
        if k not in derivative_cache:
            derivative_cache[k]=mesh(model.build(offset))
            if len(derivative_cache)>32:derivative_cache.popitem(last=False)
        return derivative_cache[k]
    if iterations is None:iterations=min(14,max(8,4+2*math.ceil(len(model.q)/block_size)))
    deadline=time.monotonic()+max(1.,float(max_seconds));search_deadline=deadline-(min(8.,max_seconds*.06) if adaptive else 0.)
    timed_out=lambda:time.monotonic()>=search_deadline
    convergence='iteration_limit';stagnant=0;trust_radius=.12;profile_visited=set()
    view_cache={} if view_cache is None else view_cache;fit=[];audit=[];audit_invalid=False
    for i,v in enumerate(items):
        if v['split']=='fit':
            if i not in view_cache:view_cache[i]=View(v)
            fit.append(view_cache[i])
        if v['split']=='audit':
            try:
                if i not in view_cache:view_cache[i]=View(v)
                audit.append(view_cache[i])
            except Exception:audit_invalid=True
    if not fit:raise ValueError('Need at least one usable fitting view')
    ortho_mode=all(v.v.get('projection')=='orthographic' for v in fit+audit)
    if not ortho_mode and any(v.v.get('projection')=='orthographic' for v in fit+audit):raise ValueError('mixed projections unsupported')
    # Duplicate view directions do not constitute independent evidence.
    def axis(v):
        return basis(v.v['front'])[2] if ortho_mode else np.asarray(v.v['R'])[2]
    independent_audit=[i for i,a in enumerate(audit) if not any(axis(a)@axis(b)>math.cos(math.radians(5)) for b in fit)]
    audit_independent=bool(independent_audit) and not audit_invalid
    if len(fit)+len(audit)<=4:audit_independent=audit_independent and len(independent_audit)==len(audit)
    # Evidence from near-duplicate fitting views shares a single weight;
    # independent confidence is optional and defaults to one, not inferred
    # from the CAD prediction. Audit is separate from candidate fitting.
    groups=[]
    for i,v in enumerate(fit):
        for g in groups:
            if axis(v)@axis(fit[g[0]])>math.cos(math.radians(5)):g.append(i);break
        else:groups.append([i])
    weights=np.ones(len(fit))
    for g in groups:
        for j in g:weights[j]=float(fit[j].v.get('confidence',1.))/len(g)
    if not np.isfinite(weights).all() or np.any(weights<=0) or np.any(weights>1):raise ValueError('invalid view confidence')
    weights/=weights.sum()
    fg=lambda before,after,**kw:fit_gate(before,after,weights=weights,groups=groups,**kw)
    mean=lambda score:float(np.average(score,weights=weights))
    commit_authorized=audit_independent and len(groups)>=2
    q=model.q.copy();current_geometry=model.initial;tris=mesh(current_geometry) if initial_mesh is None else initial_mesh;baseline_mesh=tris
    tracker=FaceTracker(model.initial,preanalysis.get('geometry') if preanalysis else None)
    R=np.eye(3);pose_anchor=R.copy();pose_ambiguous=False
    start=scores(fit,tris,R);events=[dict(stage='view_policy',fit_views=len(fit),audit_views=len(audit),independent_audit_views=len(independent_audit),all_fit_views_used=True)]
    if preanalysis is not None:events.append({'stage':'analysis','valid_views':preanalysis.get('valid_views'),'requested_views':preanalysis.get('requested_views'),'shared_observation_channels':True})
    if not commit_authorized:events.append({'stage':'audit_authority','reason':'No independent audit or insufficient fit directions; candidate analysis permitted, commit prohibited'})
    if _pose_seed is not None:
        R=np.asarray(_pose_seed,float).copy()
    elif pose and ortho_mode and trusted and float(np.mean(start))>.002 and (commit_authorized or len(q)):
        # P1: shared numeric host probes several retained discrete poses,
        # and only fitting observations arbitrate them.
        fit_items=[v for v in items if v['split']=='fit']
        pose_deadline=min(search_deadline,time.monotonic()+max(8.,.43*max_seconds)) if adaptive else search_deadline
        q,R,pose_ambiguous,pose_events=solve_pose_hypotheses(model,fit,fit_items,groups,weights,tris,start,pose_deadline,iterations=iterations,max_seconds=max_seconds)
        events.extend(pose_events);pose_anchor=R.copy()
        if np.any(q!=model.q):
            current_geometry=model.build(q);tris=mesh(current_geometry)
            tracker.update(current_geometry)
            events.append(dict(stage='pose_profile',accepted=True,changed_fields=int(np.count_nonzero(q-model.q))))
        # Minor pose adjustments remain inside the selected hypothesis; do
        # not consume audit data or turn uncertain major rotation into a flip.
        for angle in (3.,1.):
            if timed_out():break
            b=scores(fit,tris,R);pool=[]
            for ax in np.eye(3):
                for sign in (-1,1):
                    rr=Rotation.from_rotvec(ax*math.radians(angle)*sign).as_matrix()@R
                    pool.append((mean(scores(fit,tris,rr)),rr))
            rr=min(pool,key=lambda x:x[0])[1]
            if fit_gate(b,scores(fit,tris,rr),weights=weights):
                contrast=band_evidence(fit,tris,R,tris,rr)
                supported=contrast['axes']>=2 and contrast['mask']>.004 and contrast['edge']>-.02
                events.append(dict(stage='fine_pose',angle=angle,accepted=supported,evidence=contrast))
                if supported:R=rr
    pose_finished=time.monotonic()
    post_pose=mean(scores(fit,tris,R))
    # Estimated pinhole camera modes are nuisance variables. Project them out
    # instead of either moving the camera or disabling all shape refinement.
    if not trusted and ortho_mode:
        iterations=0;events.append({'stage':'permissions','reason':'untrusted orthographic calibration'})
    def nuisance_camera(t,r,frame):
        if trusted or ortho_mode:return {}
        xyz=t.reshape(-1,3);ctr=(xyz.min(0)+xyz.max(0))/2;size=float(np.ptp(xyz,axis=0).max())
        h=.012;result={}
        for i,v in enumerate(fit):
            result[i]=[]
            cam=v.v;R0=np.asarray(cam['R'],float);t0=np.asarray(cam['t'],float);K0=np.asarray(cam['K'],float)
            for k in range(7):
                def pert(sign):
                    d=h*sign;v1=dict(cam)
                    if k<3:
                        rr=Rotation.from_rotvec(np.eye(3)[k]*d).as_matrix()@R0
                        v1.update(R=rr,t=t0+(R0-rr)@ctr)
                    elif k<6:v1['t']=t0+np.eye(3)[k-3]*size*d
                    else:
                        K=K0.copy();K[0,0]*=math.exp(d);K[1,1]*=math.exp(d);v1['K']=K
                    return v.residual(t,r,v1)
                col=(pert(1)-pert(-1))*math.sqrt(weights[i])/(2*h)
                result[i].append(col*frame.scale[frame.slices[i]])
        return result
    frame=None;frame_key=None
    def frame_for(shape,tri,rotation,tracks):
        nonlocal frame_key,frame
        key=(getattr(tri,'content_digest',None),np.asarray(rotation).tobytes(),json.dumps(tracks,sort_keys=True))
        if key==frame_key and frame is not None:return frame
        frame=EvidenceFrame(shape,fit,weights,groups,rotation,triangles=tri,tracks=tracks);frame_key=key
        return frame
    def resid(t,r):return frame.vector(t,r)
    from structural13 import diagnose,pose_summary,propose_edit,verified_repairs
    from echo_preview import SEVERE
    from observation13 import axis_count
    can_review=bool(not return_proposal and echo_enabled and pose and iterations and model.source)
    poses=pose_summary(events,weights) if can_review else []
    pending=None
    extra_calls=mock_calls=0
    def request_once(node,source_frame,review,history):
        nonlocal pending,extra_calls,mock_calls
        if pending is not None or not review['eligible'] or timed_out():return
        review.update(after_pose=post_pose,continuous_gain=post_pose-mean(source_frame.scores))
        review['trajectory']=[dict(phase=x.get('phase'),rank=x.get('rank'),accepted=x.get('accepted'),
            fields=x.get('fields',[]),observable=x.get('observable_fraction',[]),
            unexplained=x.get('unexplained_fraction')) for x in history[-4:]]
        info=dict(stage='echo',node=node,mode=review['mode'],fit_selected=False)
        def bounded_proposer(req,images):
            nonlocal extra_calls,mock_calls
            remaining=search_deadline-time.monotonic()
            if remaining<3:raise TimeoutError('insufficient proposal budget')
            if extra_calls+mock_calls:raise ValueError('single proposal budget')
            if structural_provider is not None:
                mock_calls+=1;return structural_provider(req,images)
            from correction10 import request_json
            extra_calls+=1
            return request_json(req,images,cap=4096,timeout=.65*remaining)
        then=time.monotonic()
        proposal=None
        try:
            proposal,detail=propose_edit(source_frame,model,q,R,review,
                bounded_proposer if structural_ai else None,directory=evidence_dir,cached=structural_candidate)
            info.update(detail)
        except Exception as exc:
            info.update(status='proposal_failed',error=type(exc).__name__+' '+str(exc)[:160])
        info['request_seconds']=time.monotonic()-then
        events.append(info)
        pending=review,source_frame,proposal,info

    tried=set();salience={}
    if not len(q):events.append({'stage':'parameterization','reason':'no certified editable coordinates; pose and observation analysis remain active'})
    for i in range(iterations):
        if timed_out():convergence='budget_exhausted';events.append({'stage':'budget','reason':'numeric time budget exhausted'});break
        if not len(q):convergence='no_parameters';break
        if adaptive and i>=2 and stagnant>=2 and len(tried)>=len(model.q):
            convergence='stalled';events.append({'stage':'convergence','reason':'two stalled passes after parameter coverage','passes':i});break
        if adaptive and i>=2 and float(mean(scores(fit,tris,R)))<.003:
            convergence='small_fit_residual';break
        frame=frame_for(current_geometry,tris,R,tracker.snapshot())
        tracker.observe(frame)
        b=frame.scores;r=frame.residual;cols=[];active=[];outer=[];attributions=[]
        # Previously unexplored parameters are prioritized, then strongest
        # residual sensitivities. Limit expensive CAD perturbations per stage.
        limit=4 if _branch_probe else block_size if schedule else 24
        if schedule and costs:
            limit=min(limit,max(1,int(.52*(search_deadline-time.monotonic())/max(.01,np.median(costs)))))
        # Spend later blocks on independent, high projected gain per second.
        def priority(j):
            return salience.get(j,0.)/max(.001,field_cost.get(j,1.))
        order=sorted(range(len(q)),key=lambda j:(j in tried,-priority(j),j))
        if schedule and len(order)>limit and hasattr(model,'originating_operations'):
            links=[set(model.originating_operations(f[0])) for f in model.fields]
            anchor=links[order[0]]
            order.sort(key=lambda j:(j in tried,not bool(anchor & links[j]),-priority(j)))
        order=order[:limit]
        # Reserve a material share of the remaining wall time for solving,
        # candidate checking and further passes. A partial but stable
        # linearization is preferable to using the whole budget on derivatives.
        linear_start=time.monotonic();remaining=max(0.,search_deadline-linear_start)
        linear_deadline=linear_start+(.58*remaining if adaptive else remaining)
        derivative_processed=0
        for j in order:
            if timed_out() or (adaptive and cols and time.monotonic()>=linear_deadline):break
            if schedule and costs and time.monotonic()+.8*np.median(costs)>linear_deadline:break
            field_start=time.monotonic()
            tried.add(j);derivative_processed+=1;d=np.zeros(len(q));found=False
            for h in (.035,.075):
                if timed_out():break
                d[j]=h
                try:
                    plus=sample(q+d);minus=sample(q-d)
                    c=(resid(plus,R)-resid(minus,R))/(2*h)
                    if timed_out():break
                    c2=(resid(sample(q+d/2),R)-resid(sample(q-d/2),R))/h
                    if np.linalg.norm(c-c2)>.9*max(np.linalg.norm(c),np.linalg.norm(c2),1e-8):continue
                    c=(c+c2)/2;cols.append(c);active.append(j);attr=frame.parameter_attribution(c);attr['source_operations']=model.originating_operations(model.fields[j][0]) if hasattr(model,'originating_operations') else [];attributions.append(attr);persistent=sum(abs(x['misfit_alignment']) for x in attr['faces'] if x.get('track_confident') and x.get('track_history_groups',0)>=2 and x['residual_groups']>=2)
                    salience[j]=abs(attr['total_gradient'])+.5*attr['local_evidence']+.15*persistent
                    dims=lambda X:np.ptp(X.reshape(-1,3),axis=0)
                    outer.append(float(np.linalg.norm(dims(plus)-dims(minus))/max(2*h*np.linalg.norm(dims(tris)),1e-9)))
                    found=True;break
                except (ValueError,Unsupported,RuntimeError):continue
            if not found:salience[j]=0.
            field_cost[j]=time.monotonic()-field_start;costs.append(field_cost[j])
        if schedule and derivative_processed==0:
            convergence='insufficient_probe_budget'
            events.append(dict(stage='budget',reason='estimated derivative exceeds remaining allocation'))
            break
        if not cols:stagnant+=1;events.append({'stage':'numeric','reason':'no stable editable columns','derivative_attempted':derivative_processed,'solver_called':False});continue
        J=np.column_stack(cols);N=[]
        blocks=nuisance_camera(tris,R,frame)
        for j,c in frame.relative_depth_blocks():blocks.setdefault(j,[]).append(c)
        local_blocks=[(frame.slices[j],c) for j,c in sorted(blocks.items())]
        if ortho_mode:
            for ax in np.eye(3):
                h=.025;N.append((resid(tris,Rotation.from_rotvec(ax*h).as_matrix()@R)-resid(tris,Rotation.from_rotvec(-ax*h).as_matrix()@R))/(2*h))
            N.append(frame.zoom_column(tris,R))
        stage='joint'
        use=np.arange(len(active))
        if iterations>=3 and i==0:
            j=np.flatnonzero(np.asarray(outer)>.04)
            if len(j):use=j;stage='envelope'
        elif iterations>=3 and i==1:
            j=np.flatnonzero((np.asarray(outer)<=.04)&(np.asarray([a.get('local_evidence_any',a['local_evidence']) for a in attributions])>1e-9))
            if len(j):
                N.extend(J[:,k] for k in range(len(active)) if k not in set(j));use=j;stage='local_conditional'
        J=J[:,use];active=[active[k] for k in use];attrs=[attributions[k] for k in use]
        from observation13 import BlockNuisance
        projector=BlockNuisance(local_blocks,N)
        J,U,s,V,rp,authority=frame.authorize(J,projector,allow_single_depth=trusted and not pose_ambiguous)
        leverage=np.sum(V**2,axis=0)
        for k,j in enumerate(active):
            gain=float(J[:,k]@rp)**2/(float(J[:,k]@J[:,k])+.015**2)
            salience[j]=float(leverage[k]*(gain+.1*attrs[k]['local_evidence']))
        authority['observable_fraction']=leverage.tolist()
        authority['gain_per_second']=[priority(j) for j in active]
        authority['information']={'fields':[model.fields[j][0] for j in active],
            'matrix':(J.T@J).tolist(),'ridge':.015,'frame':'fit_linearization',
            'at_parameters':q.tolist(),'rotation':R.tolist(),'host_fields':[f[0] for f in model.fields],
            'source_sha256':hashlib.sha256(model.source.encode()).hexdigest() if model.source else None}
        for mode in authority['modes']:
            mode['parameter_direction']=[dict(field=model.fields[j][0],coefficient=float(v)) for j,v in zip(active,mode.pop('direction')) if abs(v)>.05]
        accepted=False;accepted_scale=None;trust_ratio=None
        if len(s):
            # r and J are both projected off the same nuisance span, with the same frozen evidence row scales.
            from observation13 import project_nuisance
            coeff=U.T@rp;step=-V.T@(coeff*s/(s*s+.015**2))
            d=np.zeros(len(q));d[active]=step*min(1,trust_radius/max(np.max(abs(step)),1e-12))
            used_single_depth=any(m.get('authority')=='metric_depth_single' for m in authority['modes'])
            for scale in (1.,.5,.25):
                if timed_out():break
                candidate=q+scale*d
                try:candidate_geometry=model.build(candidate);t=mesh(candidate_geometry)
                except (ValueError,Unsupported,RuntimeError):continue
                if fg(b,scores(fit,t,R)):
                    if used_single_depth:
                        support=transition_evidence(fit,groups,tris,R,t,R,trusted=trusted)
                        if support['oppose_groups'] or (not support['metric_groups'] and len(support['support_groups'])<2):continue
                    if adaptive or _branch_probe:
                        _,new_rp,_=project_nuisance(np.empty((len(rp),0)),projector,frame.vector(t,R))
                        pred=float(rp@rp-(rp+J@(scale*d[active]))@(rp+J@(scale*d[active])))
                        if pred<=1e-10:continue
                        trust_ratio=float((rp@rp-new_rp@new_rp)/pred)
                        if not np.isfinite(trust_ratio) or trust_ratio<.1:continue
                    accepted_scale=scale;q,tris,current_geometry=candidate,t,candidate_geometry;accepted=True;break
        if accepted:
            try:tracker.update(current_geometry)
            except Exception:tracker.invalidate(current_geometry);events.append({'stage':'face_tracking','reason':'identity transfer unavailable'})
        stagnant=0 if accepted else stagnant+1
        if adaptive:
            if not accepted or trust_ratio is not None and trust_ratio<.25:trust_radius=max(.035,.65*trust_radius)
            elif accepted_scale==1. and trust_ratio is not None and trust_ratio>.75:trust_radius=min(.22,1.25*trust_radius)
        events.append({'stage':'numeric','phase':stage,'accepted':accepted,'derivative_attempted':derivative_processed,'solver_called':bool(len(s)),'camera_nuisance_modes':projector.rank,'fields':[model.fields[j][0] for j in active],'parameter_attribution':dict(zip([model.fields[j][0] for j in active],attrs)),'trust_radius_next':trust_radius,'trust_ratio':trust_ratio,'linearization_partial':derivative_processed<len(order),'requested_derivatives':len(order),**authority})
        # One optional nonlinear profile for unresolved small features.
        # Do not exhaust a grossly mismatched model with coordinate scans.
        if (not accepted and not _branch_probe and not profile_visited and mean(b)<=SEVERE
                and len(tried)==len(q) and not timed_out() and search_deadline-time.monotonic()>2):
            prof,info=profile_coordinate(model,q,R,frame,active,J,V,attrs,min(search_deadline,time.monotonic()+max(6,min(25,max_seconds*.15))),trusted=trusted,pose_ambiguous=pose_ambiguous,visited=profile_visited)
            events.append(dict(stage='profile',**info))
            if prof is not None:
                q,tris,current_geometry=prof['q'],prof['tri'],prof['geometry'];tracker.update(current_geometry);stagnant=0
        if i==1 and can_review and post_pose>SEVERE and not timed_out():
            history=[x for x in events if x['stage']=='numeric']
            probe_frame=frame_for(current_geometry,tris,R,tracker.snapshot())
            early=diagnose(probe_frame,trusted=trusted,authorized=commit_authorized,ambiguous=pose_ambiguous,
                passes=history,profiles=[],convergence='probe',covered=False,stalled=stagnant,
                enabled=True,node='A',poses=poses)
            events.append(dict(stage='review_A',eligible=early['eligible'],reason=early['reason'],
                               fields_probed=len(tried),loss=early['fit_loss']))
            request_once('A',probe_frame,early,history)
            if pending is not None and pending[2] is not None:
                convergence='early_proposal'
                break
    events.append(dict(stage='probe_cost',count=len(costs),median_seconds=float(np.median(costs)) if costs else None,
                       block_limit=block_size if schedule else None))
    if timed_out():convergence='budget_exhausted'
    numeric=[e for e in events if e['stage']=='numeric']
    final=scores(fit,tris,R);selected=None;selected_reason=None
    current_shape=current_geometry
    if return_proposal:
        # A pose or rebuild probe is fit-only. Never recurse into routing or audit.
        return q,R,dict(numeric_solver_called=any(x.get('solver_called') for x in numeric),
                        convergence_status=convergence,events=events)
    last_frame=frame_for(current_shape,tris,R,tracker.snapshot())
    search_finished=time.monotonic()
    pattern={}
    discrete=None
    profiles=[e for e in events if e['stage']=='profile']
    if (can_review and commit_authorized and trusted and ortho_mode and not pose_ambiguous
            and pending is None and numeric and stagnant>=2 and len(tried)==len(q)
            and convergence not in ('budget_exhausted','insufficient_probe_budget')
            and search_deadline-search_finished>3):
        from pattern11 import search
        try:
            discrete,pattern=search(last_frame,current_shape,pose_anchor,
                min(search_deadline,search_finished+.28*max_seconds))
        except Exception as exc:
            pattern=dict(status='unavailable',error=type(exc).__name__+' '+str(exc)[:160])
        events.append(dict(stage='pattern',seconds=time.monotonic()-search_finished,**pattern))
    late=diagnose(last_frame,trusted=trusted,authorized=commit_authorized,ambiguous=pose_ambiguous,
        passes=numeric,profiles=profiles,convergence='budget_exhausted' if timed_out() else convergence,
        covered=len(tried)==len(q),stalled=stagnant,enabled=can_review,node='B',poses=poses,pattern=pattern)
    late.update(after_pose=post_pose,continuous_gain=post_pose-mean(final),pattern=pattern)
    if discrete is not None:
        late.update(eligible=False,mode='geometry',reason='stable_discrete_geometry')
    elif pending is None:
        request_once('B',last_frame,late,numeric)
    route=late
    incumbent=(tris,R,final)
    # All challengers compete against both the input and the geometric incumbent.
    # The final independent audit below is run only after this fit-only decision.
    if discrete is not None or pending is not None:
        if pending is not None:
            route,source_frame,proposal,info=pending
        else:
            proposal=discrete[0]
            info=dict(stage='discrete_candidate',fit_selected=False)
            events.append(info)
        t0=time.monotonic()
        try:
            if proposal is not None:
                if timed_out():raise TimeoutError('proposal budget exhausted')
                pq=proposal.q.copy()
                if discrete is not None:
                    _,pt,ps,pr=discrete
                else:
                    pr=np.eye(3) if info.get('coordinates')=='world' else source_frame.R
                    pt=mesh(proposal.initial);ps=scores(fit,pt,pr)
                info.update(raw_fit=ps.tolist(),incumbent_fit=final.tolist())
                remaining=search_deadline-time.monotonic()
                rebuilt=info.get('status')=='candidate_rebuilt'
                if rebuilt and remaining>4 and mean(ps)>.003:
                    trial,_,probe=refine(proposal,[v for v in items if v['split']=='fit'],
                        trusted=trusted,iterations=2,return_proposal=True,max_seconds=.75*remaining,
                        view_cache=dict(enumerate(fit)),initial_mesh=pt,_pose_seed=pr,_branch_probe=True)
                    info['refinement']=probe
                    tt=mesh(proposal.build(trial));ts=scores(fit,tt,pr)
                    if fg(ps,ts):pq,pt,ps=trial,tt,ts
                gains=final-ps
                axes=axis_count(fit,np.flatnonzero(gains>.001))
                info.update(proposed_fit=ps.tolist(),support_axes=axes)
                margin=max(.003,.15*mean(final)) if rebuilt else .003
                if rebuilt:
                    info['verified_repair_axes']=verified_repairs(source_frame,pt,pr,info['diagnosis'])
                    axes=min(axes,info['verified_repair_axes'])
                conflicts=protected_feature_conflicts(last_frame,pt,pr)
                info['incumbent_conflicts']=conflicts
                if (not timed_out() and not conflicts and axes>=2 and mean(gains)>margin
                        and fg(final,ps,eps=.003) and fg(start,ps)):
                    current_shape=proposal.build(pq)
                    selected,selected_reason,q,tris,final,R=proposal,'structural',pq,pt,ps,pr
                    info.update(fit_selected=True)
        except Exception as exc:
            info.update(status='proposal_failed',error=type(exc).__name__+' '+str(exc)[:160])
        info['seconds']=info.get('request_seconds',0.)+time.monotonic()-t0
    audit_start=time.monotonic()
    audit_error=None
    incumbent_audit=None
    try:
        audit0=scores(audit,baseline_mesh,np.eye(3))
        af=scores(audit,tris,R)
        if selected is not None and commit_authorized:
            # Fixed comparison only. A veto never opens another search.
            incumbent_audit=scores(audit,incumbent[0],incumbent[1])
    except Exception as exc:
        audit_error=type(exc).__name__+': '+str(exc)[:160];audit0=np.array([]);af=np.array([]);commit_authorized=False
        events.append({'stage':'final_audit','reason':audit_error})
    candidate_fit=final.copy()
    safeguards={'allowed':True,'protected_feature_conflicts':[],'large_pose_supported':True,'metric_depth_contradiction':False}
    # One final candidate is chosen on fit only. Apply additional evidence
    # safeguards before the irrevocable commit, never optimize on audit.
    if commit_authorized:
        try:
            angle=float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))
            if angle>8 and ortho_mode:
                ev=transition_evidence(fit,groups,tris,np.eye(3),tris,R,trusted=trusted)
                ok,why=pose_change_authorized(ev,angle,ambiguous=pose_ambiguous)
                safeguards.update(large_pose_supported=bool(ok),large_pose_reason=why)
                if not ok:safeguards['allowed']=False
            if ortho_mode and trusted and (np.any(q) or angle>1e-6 or selected is not None):
                band=band_guard(fit,audit,baseline_mesh,tris,R,shape=current_shape,ambiguous=pose_ambiguous)
                safeguards['resolved_evidence']=band
                if not band['allowed']:safeguards['allowed']=False
            if mean(start)<.20:
                # Strong prior fit means preserve independently well-explained
                # regions; this never uses an actual GT IoU threshold.
                base_frame=EvidenceFrame(model.initial,fit,weights,groups,np.eye(3),triangles=baseline_mesh)
                conf=protected_feature_conflicts(base_frame,tris,R)
                safeguards['protected_feature_conflicts']=conf
                if conf:safeguards['allowed']=False
            if any(v.depth_reason=='metric' for v in fit+audit):
                for vs in (fit,audit):
                    if not vs:continue
                    info=transition_evidence(vs,[[i] for i in range(len(vs))],baseline_mesh,np.eye(3),tris,R,trusted=trusted)
                    if any(z['metric_depth_pixels']>=12 and z['metric_depth_gain']<-.025 or z['metric_depth_lost']>max(8,.04*z['metric_depth_pixels']) for z in info['views']):
                        safeguards['metric_depth_contradiction']=True;safeguards['allowed']=False
        except Exception as exc:
            safeguards.update(allowed=False,error=type(exc).__name__+': '+str(exc)[:150])
    if incumbent_audit is not None and commit_authorized:
        preserved=gate(incumbent[2],final,incumbent_audit,af,weights=weights,groups=groups)
        safeguards.update(incumbent_audit=incumbent_audit.tolist(),incumbent_preserved=bool(preserved))
        if not preserved:safeguards['allowed']=False
    events.append(dict(stage='final_safeguards',**safeguards))
    accepted=bool(commit_authorized and safeguards['allowed'] and gate(start,final,audit0,af,weights=weights,groups=groups))
    candidate_audit=af.copy()
    if not accepted:q=model.q.copy();R=np.eye(3);final=start;af=audit0;selected=None;selected_reason=None
    if accepted and selected_reason=='structural':
        try:tracker.update(selected.build(q))
        except Exception:tracker.invalidate(selected.build(q));events.append({'stage':'face_tracking','reason':'structural correspondence unresolved'})
    tracking=dict(events=tracker.events,final_tracks=tracker.snapshot() if accepted else tracker.initial,identity_is_hypothesis=True)
    diagnostic='analysis_candidate_only_no_independent_audit' if not commit_authorized else 'structural_candidate_committed' if accepted and selected_reason=='structural' else 'numerical_update_committed' if accepted and (any(e.get('accepted') for e in numeric) or any(e.get('stage') in ('pose_profile','profile') and e.get('accepted') for e in events)) else ('pose_only_committed' if accepted else 'audit_or_fit_rollback' if any(e.get('accepted') for e in numeric) else 'no_authorized_update')
    report=dict(status='accept' if accepted else 'rollback',refinement_outcome=diagnostic,
                analysis_entered=True,parameter_count=len(model.fields),attempted_parameter_count=len(tried),attempted_parameter_ids=[model.fields[j][0] for j in sorted(tried)],selected_parameter_count=len(q),structural_committed=accepted and selected_reason=='structural',reparameterized_commit=accepted and selected_reason=='exact_reparameterization',numeric_attempted=bool(numeric),numeric_solver_called=any(e.get('solver_called') for e in numeric),numeric_candidate_accepted=any(e.get('accepted') for e in numeric) or any(e.get('stage') in ('pose_profile','profile') and e.get('accepted') for e in events),
                numeric_committed=diagnostic=='numerical_update_committed',fit_before=start.tolist(),fit_final=final.tolist(),audit_before=audit0.tolist(),audit_final=af.tolist(),events=events,
                commit_authorized=commit_authorized,commit_safeguards=safeguards,face_tracking=tracking,observation_cache=[v.stats() for v in fit+audit],audit_error=audit_error,time_budget_seconds=float(max_seconds),time_budget_reached=timed_out() or convergence=="insufficient_probe_budget",convergence_status=convergence,adaptive_iterations=adaptive,profiled_fields=sorted(profile_visited),candidate_fit_scores=candidate_fit.tolist(),rotation=R.tolist(),log_parameters=q.tolist(),scale_source='relative only; no independently measured physical scale',
                structural_route='evidence_supported_review_candidate' if route['eligible'] else 'uncertain_or_no_numeric_evidence' if np.mean(final)>.035 else 'not_requested',edition='ECHO',echo_mode=route['mode'],structural_route_reason=route['reason'],structural_evidence=route,pose_ambiguous=pose_ambiguous,additional_api_calls=extra_calls,mock_proposal_calls=mock_calls)
    from echo_preview import VERSION, review_preview
    report.update(echo_version=VERSION,candidate_audit_scores=candidate_audit.tolist(),review_node=route['node'] if pending else None,
                  discrete_committed=bool(discrete is not None and accepted and selected is not None))
    if discrete is not None:
        report['structural_route']='geometric_pattern'
    if report['discrete_committed']:
        report.update(refinement_outcome='discrete_geometry_committed',structural_committed=False)
    used_early=bool(pending and route['node']=='A')
    early_seconds=pending[3]['request_seconds'] if used_early else 0.
    report['review_preview']=review_preview(late,
        pose_checked=any(e['stage']=='orientation_search' for e in events),
        numeric_checked=bool(numeric) and not used_early,ambiguous=pose_ambiguous)
    report['stage_seconds']=dict(pose_and_setup=pose_finished-deadline+max(1.,float(max_seconds)),
        numeric_and_diagnosis=search_finished-pose_finished-early_seconds,echo=audit_start-search_finished+early_seconds,
        final_check=time.monotonic()-audit_start)
    if selected is not None:report['selected_source']=selected.source
    return q,R,report

def export(model,q,R,out):
    import cadquery as cq
    s=model.build(q)
    # Rotate rigidly around actual bbox center; benchmark scale stays unchanged.
    if not np.allclose(R,np.eye(3)):
        bb=s.BoundingBox();c=bb.center;rot=Rotation.from_matrix(R).as_rotvec();angle=np.linalg.norm(rot)
        if angle>1e-10:s=s.rotate(c,c+cq.Vector(*(rot/angle)),math.degrees(angle))
    valid(s);p=Path(out);cq.exporters.export(s,str(p))
    re=valid(cq.importers.importStep(str(p)).val())
    if abs(re.Volume()-s.Volume())>1e-5*max(1,s.Volume()):raise ValueError('STEP volume verification failed')

def run(source,items,out,*,numeric=True,pose=True,prepared=None,trusted=False,structural_candidate=None,initial_step=None,locked_fields=None,editable_fields=None,analysis_only=False,max_seconds=180,structural_ai=False,structural_provider=None):
    from analysis13 import admit,analyze
    import shutil
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    code=Path(source).read_text(encoding='utf-8') if source is not None else None
    registered=[]
    view_policy=dict(fit_views=sum(v.get('split')=='fit' for v in items),audit_views=sum(v.get('split')=='audit' for v in items))
    selection_path=out.parent/'view_selection.json'
    if selection_path.is_file():
        selection=json.loads(selection_path.read_text(encoding='utf-8'));view_policy.update(ai_selected_groups=selection['selected_groups'],ai_selected_views=len(selection['selected_groups']),audit_visible_to_ai=selection.get('audit_visible_to_ai',False))
    for item in items:
        v=dict(item)
        for k in ('image','mask','depth_npz'):
            if k in v:v[k]=os.path.relpath(Path(v[k]).resolve(),out.resolve())
        registered.append(v)
    (out/'registered_views.json').write_text(json.dumps(dict(views=registered,camera_calibration='trusted' if trusted else 'estimated'),indent=2))
    if code is not None:(out/'initial.py').write_text(code,encoding='utf-8')
    try:m,admission=prepared if prepared is not None else admit(step=initial_step,source=code)
    except Exception as exc:
        (out/'report.json').write_text(json.dumps(dict(status='initial_geometry_unavailable',view_policy=view_policy,analysis_entered=False,numeric_attempted=False,numeric_committed=False,reason=type(exc).__name__+': '+str(exc)[:250]),indent=2))
        raise
    # Respect named user locks; an unrecognized field is not silently ignored.
    known={f[0] for f in m.fields}
    requested=set(locked_fields or [])|set(editable_fields or [])
    missing=requested-known
    if missing:
        admission['unknown_user_fields']=sorted(missing)
        # If mapping is ambiguous, preserve shape and report analysis only.
        analysis_only=True
    if (locked_fields or editable_fields is not None) and (structural_candidate is not None or structural_ai):
        admission['structural_candidate_disabled']='explicit user locks/editability constraints'
        structural_candidate=None;structural_ai=False
    if hasattr(m,'fields') and (locked_fields or editable_fields is not None):
        allowed=known-set(locked_fields or [])
        if editable_fields is not None:allowed&=set(editable_fields)
        m.fields=[field for field in m.fields if field[0] in allowed];m.q=np.zeros(len(m.fields))
    # Analysis precedes parameter authorization and export, including pose-only B-Reps.
    views_cache={};first_mesh=None
    try:
        first_mesh=mesh(m.initial);analysis=analyze(m.initial,items,split='fit',view_cache=views_cache,triangles=first_mesh)
    except Exception as exc:analysis=dict(analysis_entered=True,analysis_complete=False,reason=type(exc).__name__+': '+str(exc)[:180])
    (out/'analysis.json').write_text(json.dumps(analysis,indent=2))
    try:(out/'parameter_graph.json').write_text(json.dumps(m.graph(geometry=analysis.get('geometry')),indent=2))
    except Exception as exc:(out/'parameter_graph.json').write_text(json.dumps(dict(error=type(exc).__name__)))
    if m.source is not None:(out/'parameterized_initial.py').write_text(m.source,encoding='utf-8')
    export(m,m.q,np.eye(3),out/'initial.step')
    initial_model=m
    def rollback(reason,status,partial=None):
        shutil.copyfile(out/'initial.step',out/'result.step')
        if initial_model.source is not None:(out/'refined.py').write_text(initial_model.source,encoding='utf-8')
        r=dict(status=status,view_policy=view_policy,analysis_entered=True,analysis_complete=analysis['analysis_complete'],parameterization=admission,
               numeric_attempted=None if status=='refinement_error_rolled_back' else False,numeric_solver_called=None if status=='refinement_error_rolled_back' else False,numeric_committed=False,refinement_outcome='analysis_only',reason=reason,additional_api_calls=0,adapter='native13',errors=[],final_score=None,score_definition='native view loss; unavailable when optimization is not run')
        if partial:r.update(numeric_attempted=partial.get('numeric_attempted'),numeric_solver_called=partial.get('numeric_solver_called'),refinement_outcome='export_rollback',additional_api_calls=partial.get('additional_api_calls'))
        elif status=='refinement_error_rolled_back' and structural_ai:r['additional_api_calls']=None
        (out/'report.json').write_text(json.dumps(r,indent=2));return r
    if not analysis['analysis_complete']:return rollback('missing_or_invalid_fit_observations','analysis_partial')
    if analysis_only:return rollback('analysis-only requested or unresolved user locks','analysis_only')
    try:q,R,report=refine(m,items,pose=pose,iterations=None if numeric else 0,trusted=trusted,preanalysis=analysis,max_seconds=max_seconds,view_cache=views_cache,initial_mesh=first_mesh,structural_ai=structural_ai,structural_provider=structural_provider,evidence_dir=out/"echo",echo_enabled=not (locked_fields or editable_fields is not None),structural_candidate=Path(structural_candidate).read_text(encoding='utf-8') if structural_candidate else None)
    except Exception as exc:return rollback(type(exc).__name__+': '+str(exc)[:250],'refinement_error_rolled_back')
    report.update(view_policy=view_policy,parameterization=admission,analysis_complete=analysis['analysis_complete'],adapter='native13',errors=[],final_score=max(0.,1.-float(np.mean(report['fit_final']))),score_definition='1 minus native view loss; not legacy score',audit_decision=report['status'])
    if report.get('selected_source') is not None:
        m=ParametricCAD(report.pop('selected_source'))
        (out/'selected_parameter_graph.json').write_text(json.dumps(m.graph(),indent=2))
    if m.source is not None:
        code=m.code(q)
        if not np.allclose(R,np.eye(3)):
            c=np.array(m.build(q).BoundingBox().center.toTuple());rot=Rotation.from_matrix(R).as_rotvec();angle=np.linalg.norm(rot)
            if angle>1e-10:code+=f'\nresult = result.rotate({tuple(float(x) for x in c)}, {tuple(float(x) for x in c+rot/angle)}, {math.degrees(angle)!r})'
        (out/'refined.py').write_text(code+'\n',encoding='utf-8')
    try:
        if report['status']=='rollback':shutil.copyfile(out/'initial.step',out/'result.step')
        else:export(m,q,R,out/'result.step')
    except Exception as exc:
        return rollback('export failed; '+type(exc).__name__,'export_rollback',report)
    (out/'report.json').write_text(json.dumps(report,indent=2));return report

def generate(items,out,geometry_evidence=None,*,execution_repair=False,max_views=8):
    """Explicit --direct only; no implicit API call and no CRAFT dependency."""
    from astra10 import config,BoundedClient
    from openai import OpenAI
    from batch_generation import COMPACT,extract,MODEL
    from dataclasses import replace
    cfg=config()
    if cfg.model==MODEL and 'GEAR_REASONING_EFFORT' not in os.environ:
        cfg=replace(cfg,effort='low')
    cli=BoundedClient(OpenAI(api_key=cfg.key,base_url=cfg.endpoint.rsplit('/chat/completions',1)[0],max_retries=0,timeout=cfg.timeout),cfg)
    msg=[{'type':'text','text':'Generate a CadQuery Python program for the mechanical part. Use import cadquery as cq, explicit named dimensional parameters, a single valid solid named result. No external imports except math, no IO. Use the selected complementary visual evidence and preserve uncertain features conservatively. Unseen surfaces are not proof of absence. Return plain Python only. '+COMPACT}]
    from view_selection import select_views
    fit,selection=select_views(items,maximum=max_views)
    selection['audit_visible_to_ai']=any(v.get('generation_shared',False) for v in fit)
    Path(out).parent.joinpath('view_selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    observations=[]
    for i,v in enumerate(fit):
        item={'view':i,'source_group':str(v.get('group',i)),'projection':v.get('projection','pinhole'),'image_size':[v.get('width'),v.get('height')],
              'confidence':v.get('confidence',1.0)}
        if v.get('projection')=='orthographic':
            item.update(front=v.get('front'),up_axis='world Z',bbox_longest_axis_normalized=1)
        elif 'R' in v and 'K' in v:
            item.update(camera_rotation=np.asarray(v['R']).tolist(),intrinsics=np.asarray(v['K']).tolist())
            if geometry_evidence and 'center' in geometry_evidence:
                C=-np.asarray(v['R']).T@np.asarray(v['t'])
                item['camera_center_relative_to_observed_center']=((C-np.asarray(geometry_evidence['center']))/geometry_evidence['size']).tolist()
        observations.append(item)
    geom=dict(observations=observations,scale_note='No independently measured physical size; relative camera and shape proportions only.')
    if geometry_evidence:geom['fit_geometry_summary']={k:v for k,v in geometry_evidence.items() if k not in ('center','size')}
    msg.append({'type':'text','text':'Use this fit-only geometric camera evidence. Known orthographic front vectors use world XYZ; estimated pinhole poses are uncertain and must not be treated as measured dimensions. '+json.dumps(geom,allow_nan=False)})
    for v in fit:
        msg.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(Path(v['image']).read_bytes()).decode()}})
    cli.stage_prefix="direct_initial";retry_used=False
    try:r=cli.chat.completions.create(model=cfg.model,messages=[{'role':'user','content':msg}])
    except RuntimeError as exc:
        # A returned truncation is not an execution-time bug; never complete
        # missing code by guessing. Only explicit repair permission allows
        # one fresh generation attempt, not timeout/transport retries.
        if not execution_repair or str(exc) not in ('AI output incomplete: length','AI output incomplete: incomplete'):raise
        retry_used=True;cli.stage_prefix='direct_execution_repair'
        retry_msg=list(msg)+[{'type':'text','text':'The previous output was truncated. Generate a complete, concise executable CAD program from these same fit images. Compress repetition into named loops; finish the result before the token limit. Do not make additional hypotheses.'}]
        r=cli.chat.completions.create(model=cfg.model,messages=[{'role':'user','content':retry_msg}],max_completion_tokens=getattr(cfg,'max_output',12000))
    raw=r.choices[0].message.content or ''
    code=extract(raw)
    p=Path(out);p.write_text(code+'\n',encoding='utf-8')
    p.with_suffix('.response.txt').write_text(raw,encoding='utf-8')
    if execution_repair:
        from cadquery_safe import deterministic_execution_repair
        info=dict(initial_execution_valid=False,deterministic_repair=False,paid_repair_calls=int(retry_used),truncation_retry=retry_used)
        try:valid(GeometryInterpreter().run(code));info['initial_execution_valid']=True
        except Exception as exc:
            info['initial_error']=type(exc).__name__+': '+str(exc)[:300]
            try:
                repaired,detail=deterministic_execution_repair(code);valid(GeometryInterpreter().run(repaired))
                p.with_suffix('.original.py').write_text(code,encoding='utf-8');p.write_text(repaired+'\n',encoding='utf-8')
                info.update(deterministic_repair=True,repair=detail)
            except Exception:
                # Explicitly opted-in, one additional execution-only proposal.
                # It never sees audit or ground truth and is not semantic precision evidence.
                try:
                    if retry_used:raise RuntimeError('extra generation budget already used')
                    cli.stage_prefix='direct_execution_repair';info['paid_repair_calls']=1
                    repair_prompt={'role':'user','content':'Repair execution of the following CadQuery program only. Keep all specified dimensions and design intent; do not invent missing geometry or uncertain features. Return Python code only, named result, no IO/imports except cadquery and math. If impossible return no code. Error: '+info['initial_error']+'\n'+code[:30000]}
                    rr=cli.chat.completions.create(model=cfg.model,messages=[repair_prompt],max_completion_tokens=4096)
                    raw2=rr.choices[0].message.content or '';p.with_suffix('.repair_response.txt').write_text(raw2,encoding='utf-8')
                    m2=re.search(r'```(?:python|py)?\s*\n(.*?)```',raw2,re.S);newcode=m2.group(1).strip() if m2 else raw2.strip()
                    try:valid(GeometryInterpreter().run(newcode))
                    except Exception:newcode,_=deterministic_execution_repair(newcode);valid(GeometryInterpreter().run(newcode))
                    p.with_suffix('.original.py').write_text(code,encoding='utf-8');p.write_text(newcode+'\n',encoding='utf-8');info['paid_repair_valid']=True
                except Exception as e:info['paid_repair_valid']=False;info['repair_error']=type(e).__name__+': '+str(e)[:200]
        p.with_suffix('.execution_repair.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    return p
