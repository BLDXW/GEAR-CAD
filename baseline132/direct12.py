"""Native generator-independent CadQuery parameter host (GEAR 1.3.2 research preview).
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
        return obj
    def __array_finalize__(self,obj):
        # An arithmetic/slicing result is no longer the original attributed mesh.
        self.face_ids=None;self.content_digest=None

def mesh(body):
    groups=[face_mesh(f) for f in body.Faces()]
    non=[g for g in groups if len(g)]
    if not non:raise ValueError('empty rendering mesh')
    return GeometryMesh(np.concatenate(non),np.concatenate([np.full(len(g),i,int) for i,g in enumerate(groups) if len(g)]))

# Only length arguments explicitly understood here. Counts, axes, angles,
# selectors and boolean flags cannot become mutable literals by accident.
DIMENSIONS={
    'box': (0,1,2), 'cylinder': (0,1), 'sphere':(0,), 'circle':(0,),
    'ellipse':(0,1), 'rect':(0,1), 'extrude':(0,), 'hole':(0,1),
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
        self.source=source;self.tree=ast.parse(source);defs={};assign={};counts=collections.Counter();self.kinds={}
        for n in ast.walk(self.tree):
            if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):counts[n.id]+=1
        for n in self.tree.body:
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
                k=n.targets[0].id;defs[k]=names(n.value)
                if scalar(n.value) is not None and counts[k]==1:assign[k]=n.value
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
            if isinstance(n,(ast.If,ast.IfExp,ast.While)):control|=names(n.test)
            if isinstance(n,(ast.For,ast.comprehension)):control|=names(n.iter)
            if isinstance(n,ast.Subscript):control|=names(n.slice)
            if not isinstance(n,ast.Call):continue
            method=n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
            if method in ('range','rarray','polarArray','polygon','regularPolygon','revolve','rotate','transformed','faces','edges','vertices','workplane','mirror','mirrorAboutPlane','translate','pushPoints','scale'):
                control|=set().union(*(names(x) for x in n.args),*(names(k.value) for k in n.keywords)) if method in ('range','rarray','polarArray','polygon','regularPolygon','faces','edges','vertices','mirror','mirrorAboutPlane','rotate','revolve') else set()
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
        ops={'union','cut','intersect','combine','add','fuse','translate','rotate','mirror','transformed','workplane','faces','edges','pushPoints','rarray','polarArray','revolve','sweep','loft','slot2D','cutThruAll'}
        calls=[n for n in ast.walk(self.tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in (set(DIMENSIONS)|ops)]
        node_id=lambda n:f'{n.func.attr}:{n.lineno}:{n.col_offset}'
        self.dag=[]
        for n in calls:
            deps=set(names(n))
            immediate=[node_id(k) for k in calls if any(k is j for part in [n.func.value,*n.args,*[x.value for x in n.keywords]] for j in ast.walk(part))]
            referenced=transitive(deps,defs)
            self.dag.append(dict(id=node_id(n),operation=n.func.attr,upstream_calls=sorted(set(immediate)),
                named_inputs=sorted(referenced),parameter_ids=[f[0] for f in self.fields if f[0] in referenced or any(key(x)==f[1] for x in ast.walk(n) if hasattr(x,'lineno'))]))
        self.dag.sort(key=lambda x:x['id'])
        self.q=np.zeros(len(self.fields))
        self.initial=valid(GeometryInterpreter().run(source));self.sig=topology(self.initial)
        bb=self.initial.BoundingBox();self.characteristic=max(bb.xlen,bb.ylen,bb.zlen)
        same=self.build(self.q)
        diff=self.initial.cut(same).Volume()+same.cut(self.initial).Volume()
        if diff>1e-8*max(1,self.initial.Volume()) or abs(same.Volume()-self.initial.Volume())>1e-8*max(1,self.initial.Volume()) or topology(same)!=self.sig:
            raise ValueError('Parameterization failed exact initial replay')
        self._baseline_certified=True
    def code(self,q):
        q=np.asarray(q,float)
        if q.shape!=self.q.shape or not np.isfinite(q).all() or np.any(abs(q)>.8):raise ValueError('Dimension trust region exceeded')
        vals={k:(v+self.characteristic*.15*float(t) if self.kinds.get(k)=='coordinate' else v*math.exp(float(t))) for (_,k,v),t in zip(self.fields,q) if abs(t)>1e-14}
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
        return dict(fields=[dict(id=n,site=list(k),initial=v,kind=self.kinds.get(k,'dimension')) for n,k,v in self.fields],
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
        z=tris@d;a=tris;light=d
    else:
        K=np.asarray(view['K'],float);R=np.asarray(view['R'],float);t=np.asarray(view['t'],float)
        a=tris@R.T+t
        if a[:,:,2].min()<=0:raise ValueError('Geometry behind calibrated camera')
        q=a@K.T;uv=q[:,:,:2]/q[:,:,2:];z=1/a[:,:,2];light=np.array([0,0,1.])
    buf=np.full((h,w),-np.inf);im=np.zeros((h,w),np.uint8);normal=np.zeros((h,w,3),np.float32)
    ids=np.full((h,w),-1,int) if triangle_faces is not None else None
    norm=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1)[:,None],1e-12);shade=abs(norm@light)
    for triangle_index,(xy,zz,sh,n) in enumerate(zip(uv,z,shade,norm)):
        x0,y0=np.maximum(np.floor(xy.min(0)),0).astype(int);x1,y1=np.minimum(np.ceil(xy.max(0))+1,[w,h]).astype(int)
        if x0>=x1 or y0>=y1:continue
        (a0,a1),(b0,b1),(c0,c1)=xy;den=(b1-c1)*(a0-c0)+(c0-b0)*(a1-c1)
        if abs(den)<1e-12:continue
        yy,xx=np.ogrid[y0:y1,x0:x1];i=((b1-c1)*(xx-c0)+(c0-b0)*(yy-c1))/den;j=((c1-a1)*(xx-c0)+(a0-c0)*(yy-c1))/den;k=1-i-j
        zz0=i*zz[0]+j*zz[1]+k*zz[2];window=buf[y0:y1,x0:x1];hit=(i>=-1e-8)&(j>=-1e-8)&(k>=-1e-8)&(zz0>window)
        window[hit]=zz0[hit];im[y0:y1,x0:x1][hit]=int(65+190*sh);normal[y0:y1,x0:x1][hit]=n
        if ids is not None:ids[y0:y1,x0:x1][hit]=triangle_faces[triangle_index]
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
        self._edge_weight=min(3.,.65*math.sqrt(self.mask.size/max(20,9*int(self.inner.sum())))) if self.inner.sum()>=5 else 0.
    def _key(self,tris,R,v):
        label=getattr(tris,'face_ids',None);digest=getattr(tris,'content_digest',None)
        if digest is None:
            a=np.ascontiguousarray(tris,dtype=float);digest=hashlib.blake2b(a.tobytes()+(np.asarray(label).tobytes() if label is not None else b''),digest_size=16).digest()
        camera={k:np.asarray(v[k]).tolist() if k in v else None for k in ('size','K','R','t','front','parallel_scale','projection')}
        return digest+hashlib.blake2b(np.asarray(R,dtype=float).tobytes()+json.dumps(camera,sort_keys=True).encode(),digest_size=16).digest()
    def evaluate(self,tris,R,override=None):
        v=self.v if override is None else override;key=self._key(tris,R,v)
        if key in self._cache:
            self.cache_hits+=1;self._cache.move_to_end(key);return self._cache[key]
        faces=getattr(tris,'face_ids',None)
        if faces is not None and len(faces)!=len(tris):faces=None
        a=np.asarray(tris)@R.T
        if v.get('projection','pinhole')=='orthographic':a=normalized(a)
        im,ids,depth=render_evidence(a,v,triangle_faces=faces,return_depth=True);self.renders+=1
        m=im>0;e=edge(m);inner=(cv2.Canny(im,35,90)>0)&cv2.erode(m.astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        union=(m|self.mask).sum();iou=float((m&self.mask).sum()/max(union,1))
        p=min(self.mask.shape);outline=(self.dt[e].mean() if e.any() else p)+ (dist(e)[self.outline].mean() if self.outline.any() else p)
        interior=0.
        if self.inner.sum()>=5:
            interior=min(1.,(dist(self.inner)[inner].mean()+dist(inner)[self.inner].mean())/(2*max(1.,.05*p))) if inner.sum()>=5 else 1.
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
        residual=self.channels(m,inner,dres)
        state=dict(mask=m,inner=inner,ids=ids,depth=depth,depth_residual=dres,residual=residual,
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


def fit_gate(before,after,eps=.001,delta=.01,weights=None):
    return bool(np.average(before,weights=weights)-np.average(after,weights=weights)>eps and np.max(np.asarray(after)-before)<=delta)

def gate(before,after,audit_before,audit_after,eps=.001,delta=.01,weights=None):
    return bool(fit_gate(before,after,eps,delta,weights=weights) and np.max(np.asarray(audit_after)-audit_before)<=delta and np.mean(audit_after)<=np.mean(audit_before)+eps)

def observable(J,nuisance,tol=.015):
    """Legacy mathematical test interface; share nuisance projection."""
    from observation13 import project_nuisance
    J,_,_=project_nuisance(J,nuisance)
    U,s,V=np.linalg.svd(J,full_matrices=False)
    keep=s>max(tol,(s[0]*.015 if len(s) else 0))
    return J,U[:,keep],s[keep],V[keep],s

def refine(model,items,*,trusted=False,iterations=3,structural_candidate=None,preanalysis=None,allow_reparam=True,return_proposal=False,max_seconds=180,structural_ai=False,structural_provider=None,view_cache=None,initial_mesh=None,pose=True):
    from observation13 import EvidenceFrame,scores
    from analysis13 import FaceTracker
    deadline=time.monotonic()+max(1.,float(max_seconds));timed_out=lambda:time.monotonic()>=deadline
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
    audit_independent=bool(audit) and not audit_invalid and not any(axis(a)@axis(b)>math.cos(math.radians(5)) for a in fit for b in audit)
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
    fg=lambda before,after,**kw:fit_gate(before,after,weights=weights,**kw)
    mean=lambda score:float(np.average(score,weights=weights))
    commit_authorized=audit_independent and len(groups)>=2
    q=model.q.copy();current_geometry=model.initial;tris=mesh(current_geometry) if initial_mesh is None else initial_mesh;baseline_mesh=tris
    tracker=FaceTracker(model.initial,preanalysis.get('geometry') if preanalysis else None)
    R=np.eye(3);pose_ambiguous=False
    start=scores(fit,tris,R);events=[]
    if preanalysis is not None:events.append({'stage':'analysis','valid_views':preanalysis.get('valid_views'),'requested_views':preanalysis.get('requested_views'),'shared_observation_channels':True})
    if not commit_authorized:events.append({'stage':'audit_authority','reason':'No independent audit or insufficient fit directions; candidate analysis permitted, commit prohibited'})
    if pose and ortho_mode and trusted and float(np.mean(start))>.002 and (commit_authorized or len(q)):
        pool=[]
        for i,rr in enumerate(rotations()):
            if timed_out():break
            pool.append((mean(scores(fit,tris,rr)),i,rr))
        ranked=sorted(pool,key=lambda x:(x[0],x[1]))
        events.append({'stage':'orientation_search','evaluated':len(ranked),'planned':24})
        best=ranked[0][2] if ranked else R;b=scores(fit,tris,best)
        if len(ranked)>1 and ranked[1][0]-ranked[0][0]<.002:
            other=ranked[1][2];disagreement=[]
            for v in fit:
                a=v.predict(tris,best)[0];z=v.predict(tris,other)[0]
                disagreement.append(float((a^z).sum()/max((a|z).sum(),1)))
            pose_ambiguous=float(np.mean(disagreement))>.02
        if len(ranked)<24:pose_ambiguous=True
        if fg(start,b):R=best;events.append({'stage':'orientation','accepted':True})
        else:events.append({'stage':'orientation','accepted':False})
        # Keep the selected discrete pose as a separate SE(3) variable. Small
        # continuous rotation steps depend only on fit. The audit is evaluated once at the end.
        for angle in (3.,1.):
            if timed_out():break
            b=scores(fit,tris,R);pool=[]
            for ax in np.eye(3):
                for sign in (-1,1):
                    rr=Rotation.from_rotvec(ax*math.radians(angle)*sign).as_matrix()@R
                    pool.append((mean(scores(fit,tris,rr)),rr))
            rr=min(pool,key=lambda x:x[0])[1]
            if fg(b,scores(fit,tris,rr)):R=rr
    # Estimated pinhole camera modes are nuisance variables. Project them out
    # instead of either moving the camera or disabling all shape refinement.
    if not trusted and ortho_mode:
        iterations=0;events.append({'stage':'permissions','reason':'untrusted orthographic calibration'})
    def nuisance_camera(t,r):
        if trusted or ortho_mode:return []
        xyz=t.reshape(-1,3);ctr=(xyz.min(0)+xyz.max(0))/2;size=float(np.ptp(xyz,axis=0).max())
        h=.012;result=[]
        for i,v in enumerate(fit):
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
                col=np.zeros(3*sum(x.mask.size for x in fit));offset=3*sum(x.mask.size for x in fit[:i]);col[offset:offset+3*v.mask.size]=(pert(1)-pert(-1))*math.sqrt(weights[i])/(2*h);result.append(col)
        return result
    frame=None;frame_key=None
    def frame_for(shape,tri,rotation,tracks):
        nonlocal frame_key,frame
        key=(getattr(tri,'content_digest',None),np.asarray(rotation).tobytes(),json.dumps(tracks,sort_keys=True))
        if key==frame_key and frame is not None:return frame
        frame=EvidenceFrame(shape,fit,weights,groups,rotation,triangles=tri,tracks=tracks);frame_key=key
        return frame
    def resid(t,r):return frame.vector(t,r)
    tried=set();salience={}
    if not len(q):events.append({'stage':'parameterization','reason':'no certified editable coordinates; pose and observation analysis remain active'})
    for i in range(iterations):
        if timed_out():events.append({'stage':'budget','reason':'numeric time budget exhausted'});break
        if not len(q):break
        frame=frame_for(current_geometry,tris,R,tracker.snapshot())
        tracker.observe(frame)
        b=frame.scores;r=frame.residual;cols=[];active=[];outer=[];attributions=[]
        # Previously unexplored parameters are prioritized, then strongest
        # residual sensitivities. Limit expensive CAD perturbations per stage.
        order=sorted(range(len(q)),key=lambda j:(j in tried,-salience.get(j,0),j))[:24]
        for j in order:
            if timed_out():break
            tried.add(j);d=np.zeros(len(q));found=False
            for h in (.035,.075):
                if timed_out():break
                d[j]=h
                try:
                    plus=mesh(model.build(q+d));minus=mesh(model.build(q-d))
                    c=(resid(plus,R)-resid(minus,R))/(2*h)
                    c2=(resid(mesh(model.build(q+d/2)),R)-resid(mesh(model.build(q-d/2)),R))/h
                    if np.linalg.norm(c-c2)>.9*max(np.linalg.norm(c),np.linalg.norm(c2),1e-8):continue
                    c=(c+c2)/2;cols.append(c);active.append(j);attr=frame.parameter_attribution(c);attr['source_operations']=model.originating_operations(model.fields[j][0]) if hasattr(model,'originating_operations') else [];attributions.append(attr);persistent=sum(abs(x['misfit_alignment']) for x in attr['faces'] if x.get('track_confident') and x.get('track_history_groups',0)>=2 and x['residual_groups']>=2)
                    salience[j]=abs(attr['total_gradient'])+.5*attr['local_evidence']+.15*persistent
                    dims=lambda X:np.ptp(X.reshape(-1,3),axis=0)
                    outer.append(float(np.linalg.norm(dims(plus)-dims(minus))/max(2*h*np.linalg.norm(dims(tris)),1e-9)))
                    found=True;break
                except (ValueError,Unsupported,RuntimeError):continue
            if not found:salience[j]=0.
        if not cols:events.append({'stage':'numeric','reason':'no stable editable columns','derivative_attempted':len(order),'solver_called':False});continue
        J=np.column_stack(cols);N=[frame.weight_nuisance(c) for c in nuisance_camera(tris,R)]+frame.relative_depth_nuisance()
        if ortho_mode:
            for ax in np.eye(3):
                h=.025;N.append((resid(tris,Rotation.from_rotvec(ax*h).as_matrix()@R)-resid(tris,Rotation.from_rotvec(-ax*h).as_matrix()@R))/(2*h))
        stage='joint'
        use=np.arange(len(active))
        if iterations>=3 and i==0:
            j=np.flatnonzero(np.asarray(outer)>.04)
            if len(j):use=j;stage='envelope'
        elif iterations>=3 and i==1:
            j=np.flatnonzero((np.asarray(outer)<=.04)&(np.asarray([a['local_evidence'] for a in attributions])>1e-9))
            if len(j):
                N.extend(J[:,k] for k in range(len(active)) if k not in set(j));use=j;stage='local_conditional'
        J=J[:,use];active=[active[k] for k in use];attrs=[attributions[k] for k in use]
        J,U,s,V,rp,authority=frame.authorize(J,np.column_stack(N) if N else np.empty((len(r),0)))
        for mode in authority['modes']:
            mode['parameter_direction']=[dict(field=model.fields[j][0],coefficient=float(v)) for j,v in zip(active,mode.pop('direction')) if abs(v)>.05]
        if not len(s):
            events.append({'stage':'numeric','phase':stage,'reason':'unobservable or single-view-only modes','derivative_attempted':len(order),'solver_called':False,
                           'parameter_attribution':dict(zip([model.fields[j][0] for j in active],attrs)),**authority});continue
        # r and J are both projected off the same nuisance span, with the same frozen evidence row scales.
        coeff=U.T@rp;step=-V.T@(coeff*s/(s*s+.015**2))
        d=np.zeros(len(q));d[active]=step*min(1,.12/max(np.max(abs(step)),1e-12))
        accepted=False
        for scale in (1.,.5,.25):
            candidate=q+scale*d
            try:candidate_geometry=model.build(candidate);t=mesh(candidate_geometry)
            except (ValueError,Unsupported,RuntimeError):continue
            if fg(b,scores(fit,t,R)):
                q,tris,current_geometry=candidate,t,candidate_geometry;accepted=True;break
        fallback=False
        if not accepted and not timed_out():
            # Nonlinear raster/Boolean response may defeat one linear step;
            # search a few bounded directions *inside* the authorized span.
            pool=[]
            for mode in V[:min(3,len(V))]:
                if timed_out():break
                d0=np.zeros(len(q));d0[active]=mode
                for angle in (.06,.03):
                    for sign in (-1,1):
                        cand=q+sign*angle*d0
                        try:candidate_geometry=model.build(cand);t=mesh(candidate_geometry)
                        except (ValueError,Unsupported,RuntimeError):continue
                        new=scores(fit,t,R)
                        independent=sum(any(b[j]-new[j]>.0005 for j in g) for g in groups)
                        if independent>=2 and fg(b,new,eps=.0015):
                            pool.append((mean(new),cand,t,candidate_geometry))
            if pool:
                _,q,tris,current_geometry=min(pool,key=lambda x:x[0]);accepted=True;fallback=True
        if accepted:
            try:tracker.update(current_geometry)
            except Exception:tracker.invalidate(current_geometry);events.append({'stage':'face_tracking','reason':'identity transfer unavailable'})
        events.append({'stage':'numeric','phase':stage,'accepted':accepted,'authorized_search_fallback':fallback,'derivative_attempted':len(order),'solver_called':True,'camera_nuisance_modes':len(N),'fields':[model.fields[j][0] for j in active],'parameter_attribution':dict(zip([model.fields[j][0] for j in active],attrs)),**authority})
    numeric=[e for e in events if e['stage']=='numeric']
    final=scores(fit,tris,R);selected=None;selected_reason=None
    # If the source graph did not authorize an effective deformation, attempt
    # an independent exact inverse representation of the same starting solid.
    # Its child search uses fit views only; audit is evaluated once by parent.
    if allow_reparam and not timed_out() and deadline-time.monotonic()>8 and len(model.fields)>0 and np.mean(final)>.035 and not any(e.get('accepted') for e in numeric):
        try:
            from analysis13 import infer_exact
            alternate,admission=infer_exact(model.initial)
            if alternate is not None and alternate.source!=model.source and alternate.fields:
                aq,ar,rr=refine(alternate,[v for v in items if v['split']=='fit'],trusted=trusted,iterations=2,allow_reparam=False,pose=pose,return_proposal=True,max_seconds=max(1,deadline-time.monotonic()))
                at=mesh(alternate.build(aq));ascore=scores(fit,at,ar)
                use=bool(rr.get('numeric_candidate_accepted') and fg(final,ascore))
                events.append({'stage':'reparameterization','attempted':True,'accepted':use,'kind':admission.get('kind'),'numeric_solver_called':rr.get('numeric_solver_called',False),'parameter_count':len(alternate.fields)})
                if use:
                    selected=alternate;selected_reason='exact_reparameterization';q,R,tris,final=aq,ar,at,ascore
            else:events.append({'stage':'reparameterization','attempted':True,'accepted':False,'reason':'no distinct certified representation'})
        except Exception as exc:events.append({'stage':'reparameterization','attempted':True,'accepted':False,'reason':type(exc).__name__+': '+str(exc)[:160]})
    # Final localized residual uses the same EvidenceFrame as authorization.
    current_model=selected if selected is not None else model
    current_shape=current_model.build(q) if selected is not None else current_geometry
    if selected_reason=='exact_reparameterization':
        try:tracker.update(current_shape)
        except Exception:tracker.invalidate(current_shape)
    last_frame=frame_for(current_shape,tris,R,tracker.snapshot())
    # A selected alternative representation or accepted final numerical
    # update has not yet exhausted its continuous correction directions.
    route=last_frame.route(trusted=trusted,commit_authorized=commit_authorized,
                           numeric_info=numeric,pose_ambiguous=pose_ambiguous)
    if selected_reason=='exact_reparameterization':
        route.update(eligible=False,reason='numeric_reparameterization_still_progressing')
    route_reason=route['reason'];extra_calls=0;mock_calls=0
    if structural_candidate is not None:
        if route['eligible'] and not timed_out():
            try:
                from structural13 import localized_edit
                proposal=ParametricCAD(structural_candidate)
                localized,loc=localized_edit(last_frame,current_shape,proposal.initial,R,route)
                pt=mesh(proposal.initial);candidate_scores=scores(fit,pt,R)
                if localized and fg(final,candidate_scores,eps=.003):
                    selected=proposal;selected_reason='structural';q=proposal.q.copy();tris=pt;final=candidate_scores
                events.append({'stage':'structural_candidate','fit_selected':selected_reason=='structural','localization':loc})
            except Exception as exc:events.append({'stage':'structural_candidate','fit_selected':False,'reason':type(exc).__name__+': '+str(exc)[:160]})
        else:events.append({'stage':'structural_candidate','fit_selected':False,'reason':route_reason})
    # Explicit opt-in only. The same observation frame and the same fit
    # gate decide admission; the unique independent audit remains below.
    if structural_ai and route['eligible'] and selected_reason!='structural' and not timed_out() and current_model.source:
        try:
            from structural13 import propose_edit
            def bounded_proposer(req,images):
                nonlocal extra_calls,mock_calls
                if extra_calls+mock_calls>=1:raise ValueError('single proposal budget')
                if structural_provider is not None:
                    mock_calls+=1;return structural_provider(req,images)
                from correction10 import request_json
                extra_calls+=1;return request_json(req,images,cap=4096)
            proposal,info=propose_edit(last_frame,current_model,q,R,route,provider=bounded_proposer)
            if proposal is not None:
                pt=mesh(proposal.initial);candidate_scores=scores(fit,pt,R)
                if fg(final,candidate_scores,eps=.003):
                    selected=proposal;selected_reason='structural';q=proposal.q.copy();tris=pt;final=candidate_scores
            events.append({'stage':'structural_ai','fit_selected':selected_reason=='structural',**info})
        except Exception as exc:events.append({'stage':'structural_ai','fit_selected':False,'reason':type(exc).__name__+': '+str(exc)[:160]})
    audit_error=None
    try:audit0=scores(audit,baseline_mesh,np.eye(3));af=scores(audit,tris,R)
    except Exception as exc:
        audit_error=type(exc).__name__+': '+str(exc)[:160];audit0=np.array([]);af=np.array([]);commit_authorized=False
        events.append({'stage':'final_audit','reason':audit_error})
    candidate_fit=final.copy();accepted=bool(commit_authorized and gate(start,final,audit0,af,weights=weights))
    if not accepted and not return_proposal:q=model.q.copy();R=np.eye(3);final=start;af=audit0;selected=None;selected_reason=None
    if accepted and selected_reason=='structural':
        try:tracker.update(selected.build(q))
        except Exception:tracker.invalidate(selected.build(q));events.append({'stage':'face_tracking','reason':'structural correspondence unresolved'})
    tracking=dict(events=tracker.events,final_tracks=tracker.snapshot() if accepted else tracker.initial,identity_is_hypothesis=True)
    diagnostic='analysis_candidate_only_no_independent_audit' if not commit_authorized else 'structural_candidate_committed' if accepted and selected_reason=='structural' else 'numerical_update_committed' if accepted and (selected_reason=='exact_reparameterization' or any(e.get('accepted') for e in numeric)) else ('pose_only_committed' if accepted else 'audit_or_fit_rollback' if any(e.get('accepted') for e in numeric) else 'no_authorized_update')
    report=dict(status='accept' if accepted else 'rollback',refinement_outcome=diagnostic,
                analysis_entered=True,parameter_count=len(model.fields),attempted_parameter_count=len(tried),attempted_parameter_ids=[model.fields[j][0] for j in sorted(tried)],selected_parameter_count=len(q),structural_committed=accepted and selected_reason=='structural',reparameterized_commit=accepted and selected_reason=='exact_reparameterization',numeric_attempted=bool(numeric),numeric_solver_called=any(e.get('solver_called') for e in numeric) or any(e.get('numeric_solver_called') for e in events if e['stage']=='reparameterization'),numeric_candidate_accepted=any(e.get('accepted') for e in numeric) or selected_reason=='exact_reparameterization',
                numeric_committed=diagnostic=='numerical_update_committed',fit_before=start.tolist(),fit_final=final.tolist(),audit_before=audit0.tolist(),audit_final=af.tolist(),events=events,
                commit_authorized=commit_authorized,face_tracking=tracking,observation_cache=[v.stats() for v in fit+audit],audit_error=audit_error,time_budget_seconds=float(max_seconds),time_budget_reached=timed_out(),candidate_fit_scores=candidate_fit.tolist(),rotation=R.tolist(),log_parameters=q.tolist(),scale_source='relative only; no independently measured physical scale',
                structural_route='evidence_supported_review_candidate' if route['eligible'] else 'uncertain_or_no_numeric_evidence' if np.mean(final)>.035 else 'not_requested',structural_route_reason=route_reason,structural_evidence=route,pose_ambiguous=pose_ambiguous,additional_api_calls=extra_calls,mock_proposal_calls=mock_calls)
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
    for item in items:
        v=dict(item)
        for k in ('image','mask','depth_npz'):
            if k in v:v[k]=os.path.relpath(Path(v[k]).resolve(),out.resolve())
        registered.append(v)
    (out/'registered_views.json').write_text(json.dumps(dict(views=registered,camera_calibration='trusted' if trusted else 'estimated'),indent=2))
    if code is not None:(out/'initial.py').write_text(code,encoding='utf-8')
    try:m,admission=prepared if prepared is not None else admit(step=initial_step,source=code)
    except Exception as exc:
        (out/'report.json').write_text(json.dumps(dict(status='initial_geometry_unavailable',analysis_entered=False,numeric_attempted=False,numeric_committed=False,reason=type(exc).__name__+': '+str(exc)[:250]),indent=2))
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
        r=dict(status=status,analysis_entered=True,analysis_complete=analysis['analysis_complete'],parameterization=admission,
               numeric_attempted=None if status=='refinement_error_rolled_back' else False,numeric_solver_called=None if status=='refinement_error_rolled_back' else False,numeric_committed=False,refinement_outcome='analysis_only',reason=reason,additional_api_calls=0,adapter='native13',errors=[],final_score=None,score_definition='native view loss; unavailable when optimization is not run')
        if partial:r.update(numeric_attempted=partial.get('numeric_attempted'),numeric_solver_called=partial.get('numeric_solver_called'),refinement_outcome='export_rollback',additional_api_calls=partial.get('additional_api_calls'))
        elif status=='refinement_error_rolled_back' and structural_ai:r['additional_api_calls']=None
        (out/'report.json').write_text(json.dumps(r,indent=2));return r
    if not analysis['analysis_complete']:return rollback('missing_or_invalid_fit_observations','analysis_partial')
    if analysis_only:return rollback('analysis-only requested or unresolved user locks','analysis_only')
    try:q,R,report=refine(m,items,trusted=trusted,pose=pose,iterations=3 if numeric else 0,preanalysis=analysis,max_seconds=max_seconds,view_cache=views_cache,initial_mesh=first_mesh,structural_ai=structural_ai,structural_provider=structural_provider,allow_reparam=numeric and not (locked_fields or editable_fields is not None),structural_candidate=Path(structural_candidate).read_text(encoding='utf-8') if structural_candidate else None)
    except Exception as exc:return rollback(type(exc).__name__+': '+str(exc)[:250],'refinement_error_rolled_back')
    report.update(parameterization=admission,analysis_complete=analysis['analysis_complete'],adapter='native13',errors=[],final_score=max(0.,1.-float(np.mean(report['fit_final']))),score_definition='1 minus native view loss; not legacy score',audit_decision=report['status'])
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

def generate(items,out,geometry_evidence=None):
    """Explicit --direct only; no implicit API call and no CRAFT dependency."""
    from astra10 import config,BoundedClient
    from openai import OpenAI
    cfg=config();cli=BoundedClient(OpenAI(api_key=cfg.key,base_url=cfg.endpoint.rsplit('/chat/completions',1)[0],max_retries=0,timeout=cfg.timeout),cfg)
    msg=[{'type':'text','text':'Generate a CadQuery Python program for the mechanical part. Use import cadquery as cq, explicit named dimensional parameters, a single valid solid named result. No external imports except math, no IO. Use the visual evidence and preserve uncertain features conservatively. Output only a Python code fence.'}]
    fit=[v for v in items if v['split']=='fit']
    observations=[]
    for i,v in enumerate(fit):
        item={'view':i,'projection':v.get('projection','pinhole'),'image_size':[v.get('width'),v.get('height')],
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
    r=cli.chat.completions.create(model=cfg.model,messages=[{'role':'user','content':msg}])
    raw=r.choices[0].message.content or '';m=re.search(r'```(?:python|py)?\s*\n(.*?)```',raw,re.S)
    code=m.group(1).strip() if m else raw.strip()
    p=Path(out);p.write_text(code+'\n',encoding='utf-8')
    p.with_suffix('.response.txt').write_text(raw,encoding='utf-8')
    return p
