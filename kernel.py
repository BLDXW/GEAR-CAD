"""Rectangular stock, independent vertical blind and through bores. Lengths in mm."""
import math
import tempfile
from functools import lru_cache
from pathlib import Path
import cadquery as cq
from eac import closure

EPS=1e-5

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def spec(p):
    require(p and p[0].name=='plate' and p[0].op=='box' and not p[0].parents,'stock')
    closure(p,'plate')
    a=dict(p[0].args)
    require(set(a)=={'width','length','height'} and min(a.values())>.01,'box dimensions')
    w,l,h=(a[k] for k in ('width','length','height'))
    holes={}
    for n in p[1:]:
        b=dict(n.args)
        require(n.parents==('plate',) and n.op in ('blind','through'),'unsupported feature')
        require(set(b)==({'x','y','radius'} | ({'depth'} if n.op=='blind' else set())),'parameters')
        x,y,r=b['x'],b['y'],b['radius']
        require(r>.001 and min(x,w-x,y,l-y)>r+.001,'edge breakthrough')
        require(all(math.hypot(x-u,y-v)>r+s+.001 for u,v,s,_ in holes.values()),'hole collision')
        d=b.get('depth',h)
        require(n.op=='through' or .001<d<h-.001,'blind depth')
        holes[n.name]=(x,y,r,d)
    return w,l,h,holes

def inspect(shape,p):
    w,l,h,holes=spec(p)
    require(shape.isValid() and len(shape.Solids())==1,'invalid solid count or BRep')
    solid=shape.Solids()[0]
    require(len(solid.Shells())==1 and solid.Shells()[0].Closed(),'open or inner shell')
    require(len(shape.Faces())==len(solid.Faces()) and len(shape.Edges())==len(solid.Edges()),'extra geometry')
    box=solid.BoundingBox()
    require(max(abs(x-y) for x,y in zip((box.xmin,box.ymin,box.zmin,box.xmax,box.ymax,box.zmax),
                                          (0,0,0,w,l,h)))<EPS,'envelope')
    expected=w*l*h-sum(math.pi*r*r*d for x,y,r,d in holes.values())
    volume=solid.Volume()
    require(volume>0 and math.isclose(volume,expected,rel_tol=1e-8,abs_tol=EPS),'volume')
    measured={}
    planes=0
    for face in solid.Faces():
        if face.geomType()=='PLANE':
            planes+=1
            continue
        require(face.geomType()=='CYLINDER','unknown surface')
        c=face._geomAdaptor().Cylinder()
        x,y,_=c.Location().Coord()
        require(abs(abs(c.Axis().Direction().Z())-1)<1e-10,'tilted bore')
        ids=[k for k,(u,v,_,_) in holes.items() if math.hypot(x-u,y-v)<EPS]
        require(len(ids)==1 and ids[0] not in measured,'missing or split bore')
        name=ids[0]
        r=c.Radius()
        bounds=face.BoundingBox()
        d=h-bounds.zmin
        require(abs(bounds.zmax-h)<EPS and abs(r-holes[name][2])<EPS and abs(d-holes[name][3])<EPS,'bore dimensions')
        require(math.isclose(face.Area(),2*math.pi*r*d,rel_tol=1e-7,abs_tol=EPS),'partial bore')
        through=abs(bounds.zmin)<EPS
        require(not solid.isInside((x,y,h-d/2)),'blocked bore')
        require(bool(solid.isInside((x,y,.5*(h-d) if not through else h*.001)))!=through,'exit or floor')
        measured[name]=dict(x=x,y=y,radius=r,depth=d,exit=int(through))
    require(set(measured)==set(holes) and planes==6+sum(1-v['exit'] for v in measured.values()),'features')
    return dict(plate=dict(width=box.xlen,length=box.ylen,height=box.zlen),holes=measured,
                volume=volume,solids=1,faces=len(solid.Faces()),closed=True)

@lru_cache(maxsize=64)
def build(p):
    w,l,h,holes=spec(p)
    body=cq.Solid.makeBox(w,l,h)
    for x,y,r,d in holes.values():
        z=h-d if d<h else -.01
        body=body.cut(cq.Solid.makeCylinder(r,h+.01-z,(x,y,z)))
    return body,inspect(body,p)

def read_step(data,p):
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'read.step'
        path.write_bytes(data)
        shapes=cq.importers.importStep(str(path)).vals()
        require(len(shapes)==1,'STEP roots')
        return inspect(shapes[0],p)

def artifact(p):
    body,_=build(p)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'part.step'
        cq.exporters.export(body,str(path))
        data=path.read_bytes()
    return data,read_step(data,p)
