"""Synthetic calibrated surface masks. No VISTA-CAD or camera inference."""
import json,tempfile
from pathlib import Path
import numpy as np
from eac import Node,solve,rev,dump
from plate import fixture,example,Plate,initial as old,centres
from kernel import build,require
from history import Versions
from dataclasses import replace

initial=(old[0],)+tuple(replace(n,args=n.args+tuple(zip(('x','y'),centres[n.name]))) for n in old[1:])

def surface(report,side,shape):
    # Material at the top or bottom plane, not an occlusion-aware photographic silhouette.
    h,w=shape
    y,x=np.ogrid[:h,:w]
    x=(x+.5)*report['plate']['width']/w
    y=(y+.5)*report['plate']['length']/h
    mask=np.ones(shape,bool)
    for a in report['holes'].values():
        if side=='top' or a['exit']:
            mask &= (x-a['x'])**2+(y-a['y'])**2>=a['radius']**2
    return mask

class CAD(Plate):
    score_mode='surface_iou'
    def __init__(self,rows,obs,context,masks,locked=()):
        super().__init__(rows,obs,context)
        self.masks=masks
        self.locked=locked
    def valid(self,p):
        build(p)
        return True
    def bounds(self,n):
        return {k:(.002,1e5,1.) for k,v in n.args if k in ('radius','depth')}
    def options(self,p,target):
        n=next(x for x in p if x.name==target)
        if n.op!='blind':
            return {}
        return {'make_through':replace(n,op='through',args=tuple(t for t in n.args if t[0]!='depth'))}
    def measure(self,p,rows):
        report=build(p)[1]
        out={}
        for a in rows:
            k,y,s=self.obs[a.key]
            require(s>0,'measurement scale')
            val=report['plate'] if a.owner=='plate' else report['holes'][a.owner]
            out[a.key]=(val[k]-y)/s
        return out
    audit_residual=measure
    def audit(self,p):
        report=build(p)[1]
        scores={}
        for v in {a.view for a in self.audit_rows}:
            side,mask=self.masks[v]
            require(side in ('top','bottom') and mask.ndim==2 and mask.dtype==bool and mask.any(),'surface mask')
            pred=surface(report,side,mask.shape)
            scores[v]=float((pred&mask).sum()/(pred|mask).sum())
        return self.measure(p,self.audit_rows),scores

def demo_host(bad=False):
    f=fixture()
    y,x=np.ogrid[:300,:400]
    a=(x+.5-100)**2+(y+.5-150)**2
    b=(x+.5-300)**2+(y+.5-150)**2
    top=(a>=(30 if bad else 40)**2)&(b>=20**2)
    bottom=(b>=20**2) if bad else top.copy()
    host=CAD((f.fit_rows,f.audit_rows),f.obs,'synthetic-mm-v1',
               {'auditfront':('top',top),'auditback':('bottom',bottom)},('B','plate'))
    host.direct_keys=f.direct_keys
    return host

def demo(folder):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    db=Versions(out/'history.sqlite',initial)
    try:
        require(db.latest()[0]==1,'use an empty output folder')
        base=db.export(out/'before.step')
        bad,_=solve(db,demo_host(True),'A',example,audit_id='conflicting_fixture')
        require(bad=='rollback:surface_iou' and db.latest()[0]==1,'expected surface rejection')
        good,p=solve(db,demo_host(),'A',example,audit_id='consistent_fixture')
        require(good=='accept','expected accept: '+good)
        final=db.export(out/'accepted.step')
        (out/'accepted.json').write_text(dump(p))
        require(db.restore(1),'restore failure')
        db.export(out/'restored.step')
        same=(out/'before.step').read_bytes()==(out/'restored.step').read_bytes()
        require(same and db.current()==initial,'rollback')
        summary=dict(before=base,conflicting_mask=bad,consistent_mask=good,accepted=final,restored_byte_identical=same)
        (out/'report.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))
    finally:
        db.db.close()

if __name__=='__main__':
    import sys
    demo(sys.argv[1] if len(sys.argv)>1 else tempfile.mkdtemp(prefix='cad_',dir='.'))
