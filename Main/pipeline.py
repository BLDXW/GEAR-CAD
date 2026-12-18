"""Trusted registered depth fields -> constrained circular features -> audited STEP."""
from dataclasses import dataclass
from itertools import product
import numpy as np
import cv2,json,hashlib
from eac import Node,rev,digest,encode
import vista
from kernel import spec,require,build

@dataclass(frozen=True)
class View:
    group:str
    depth:np.ndarray  # mm into stock; positive returns beyond stock must hit known background
    scale:float       # pixels/mm in rectified plane
    def key(self):
        return hashlib.sha256(np.asarray(self.depth,dtype='<f4').tobytes()).hexdigest()

@dataclass(frozen=True)
class Evidence:
    group:str
    id:str
    op:str
    args:tuple

def observe(v,p,roi,eps):
    """Opening measured at top; center depths authorize type only for straight empty bores."""
    w,l,h,_=spec(p)
    a=np.asarray(v.depth,dtype=float)
    s=v.scale
    require(s>0 and a.shape==(round(l*s),round(w*s)),'frame')
    x,y,r=roi
    require(0<r<min(x,w-x,y,l-y),'roi')
    i,j,k=round(x*s),round(y*s),round(r*s)
    z=a[j-k:j+k+1,i-k:i+k+1]
    require(z.shape==(2*k+1,2*k+1) and np.isfinite(z).all(),'missing')
    binary=(z>eps).astype('uint8')
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    rows=[]
    for c in contours:
        if len(c)<20: continue
        pts=c[:,0].astype(float)
        if pts.min()<2 or pts.max()>2*k-2: continue
        (u,vv),rad=cv2.minEnclosingCircle(c)
        if rad<6 or np.max(abs(np.linalg.norm(pts-[u,vv],axis=1)-rad))>1.5: continue
        yy,xx=np.indices(z.shape)
        d=np.hypot(xx-u,yy-vv)
        core=z[d<=rad-1.5]
        ring=z[(d>=rad+1.5)&(d<=rad+2)]
        if not ring.size or np.max(abs(ring))>eps or np.min(core)<=eps: continue
        args=(('x',(u+i-k)/s),('y',(vv+j-k)/s),('radius',rad/s))
        if core.min()>h+eps: op='through'
        elif core.max()<h-eps and np.ptp(core)<=2*eps:
            op='blind'
            args+=(('depth',float(np.median(core))),)
        else: continue
        rows.append(Evidence(v.group,v.key()[:16]+'_'+str(len(rows)),op,args))
    require(0<len(rows)<=4,'coverage')
    gray=np.uint8(np.clip(z/(h+2)*200+30,0,255))
    for n,e in enumerate(rows):
        b=dict(e.args)
        cv2.putText(gray,str(n),(round(b['x']*s)-i+k,round(b['y']*s)-j+k),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,255,1)
    return rows,cv2.imencode('.png',gray)[1].tobytes()

def compatible(seq,eps):
    if len({e.op for e in seq})!=1:return False
    a=np.array([[v for k,v in e.args] for e in seq])
    return bool(np.all(np.ptp(a,axis=0)<=2*eps))

def compile_node(name,seq):
    vals=np.array([[v for _,v in e.args] for e in seq])
    center=(vals.max(axis=0)+vals.min(axis=0))/2
    return Node(name,seq[0].op,tuple((k,float(t)) for (k,_),t in zip(seq[0].args,center)),('plate',))

def process(db,name,roi,fit,audit,*,eps=.12,provider=None):
    base=db.current()
    root=rev(base)
    stats=dict(calls=0,tokens=0)
    def end(status):
        db.log(target=name,base=root,decision=status,**stats)
        return dict(status=status,version=db.latest()[0],**stats)
    try:
        require(type(name)==str and name.isidentifier() and all(n.name!=name for n in base),'target')
        require(2<=len(fit)<=4 and 1<=len(audit)<=4 and 0<eps<np.inf,'policy')
        allviews=[*fit,*audit]
        require(len(set(v.group for v in allviews))==len(allviews)==len(set(v.key() for v in allviews)),'split')
        require(all(v.scale*eps>=1 for v in allviews),'resolution')
        for v in allviews:
            require(not db.db.execute('SELECT 1 FROM spent WHERE audit=?',(v.key(),)).fetchone(),'spent')
        db.db.execute('CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY)')
        for v in audit:
            require(not db.db.execute('SELECT 1 FROM fits WHERE id=?',(v.key(),)).fetchone(),'prior_fit')
        for v in fit: db.db.execute('INSERT OR IGNORE INTO fits VALUES(?)',(v.key(),))
        data=[observe(v,base,roi,eps) for v in fit]
        live=[seq for seq in product(*(r for r,_ in data)) if compatible(seq,eps)]
        require(live,'conflict')
        def distance(seq):
            return float(np.mean([np.hypot(dict(e.args)['x']-roi[0],dict(e.args)['y']-roi[1]) for e in seq]))
        live.sort(key=distance)
        live=[s for s in live if distance(s)-distance(live[0])<=3*eps]
        if len(live)==1:
            seq=live[0]
        else:
            if provider is None:return end('defer:ambiguous')
            msg=dict(revision=root,feature=name,views=[dict(id=v.group,markers=[
                dict(index=i,id=e.id,op=e.op,mm=dict(e.args)) for i,e in enumerate(rows)])
                for v,(rows,_) in zip(fit,data)],instruction='Pick the same opening nearest the crop centre across views. Return revision,feature,op and ids in view order only. Abstain if unclear.')
            images=[b for _,b in data]
            require(db.reserve_request(digest(encode(msg))),'duplicate')
            stats.update(calls=1,tokens=None)
            try:
                a,usage=provider(json.loads(encode(msg)),images,180)
                if type(usage)==int and usage>=0: stats['tokens']=usage
                require(type(a)==dict and set(a)=={'feature','revision','op','ids'} and
                    a['revision']==root and a['feature']==name,'schema')
                seq=next(s for s in live if [e.id for e in s]==a['ids'] and s[0].op==a['op'])
            except Exception:return end('reject:proposal')
        n=compile_node(name,seq)
        q=base+(n,)
        build(q)
        require(db.current()==base,'stale')
        for v in audit:
            require(db.claim(v.key()),'spent')
        for v in audit:
            rows,_=observe(v,base,roi,eps)
            # Independent registered target is the unique closest opening to the ROI centre.
            dist=lambda e: np.linalg.norm(np.array(list(dict(e.args).values())[:2])-roi[:2])
            rows.sort(key=dist)
            if len(rows)>1 and dist(rows[1])-dist(rows[0])<=3*eps:return end('rollback:ambiguous')
            e=rows[0]
            if e.op!=n.op or any(abs(dict(e.args)[k]-val)>eps for k,val in n.args):
                return end('rollback:geometry')
        stats['vista']=[dict(group=v.group,before=vista.depth_score(v,base,roi,eps),
                             after=vista.depth_score(v,q,roi,eps)) for v in audit]
        if not vista.gate(stats['vista']):
            return end('rollback:vista')
        ok=db.commit(root,q,evidence=[e.id for e in seq],**stats)
        return end('accepted' if ok else 'stale')
    except (ValueError,RuntimeError,ArithmeticError,cv2.error) as exc:
        return end('defer:'+str(exc))
