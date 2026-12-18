"""Analytic front/back measurements on a rectangular plate. All lengths share one unit."""
from eac import Node, Policy, Ledger, solve
import gei
import numpy as np
from pathlib import Path

initial=(Node('plate','box',(('width',40.),('length',30.),('height',8.))),
         Node('A','blind',(('radius',3.),('depth',4.)),('plate',)),
         Node('B','through',(('radius',2.),),('plate',)))
centres={'A':(10.,15.),'B':(30.,15.)}
example=Policy(1e-8,.01,2.,.0001,.00001,0.,0.,10.,.001,.001)

class Plate:
    def __init__(self,rows,observations,context,scorer=None):
        self.fit_rows,self.audit_rows=rows
        self.obs=observations  # key -> (measurement, value, sigma)
        self.context=context
        self.direct_keys=frozenset()
        self.scorer=scorer
    def valid(self,p):
        if len(p)!=3 or p[0]!=initial[0] or [n.name for n in p[1:]]!=['A','B']:
            return False
        for n in p[1:]:
            a=dict(n.args)
            if n.op not in ('blind','through') or n.parents!=('plate',):
                return False
            if set(a)!=({'radius','depth'} if n.op=='blind' else {'radius'}):
                return False
            if not 0<a['radius']<10 or not 0<a.get('depth',1)<8:
                return False
        return True
    def bounds(self,n):
        return {k:(.01,9.99 if k=='radius' else 7.99,1.) for k,_ in n.args} if n.name in centres else {}
    def options(self,p,target):
        n=next(x for x in p if x.name==target)
        r=dict(n.args)['radius']
        if n.op=='blind':
            return {'make_through':Node(target,'through',(('radius',r),),n.parents)}
        # A blind depth cannot be inferred from the absence of an exit alone.
        return {}
    def measure(self,p,rows):
        out={}
        for a in rows:
            k,y,s=self.obs[a.key]
            n=next(x for x in p if x.name==a.owner)
            values=dict(n.args)
            if n.name in centres:
                values['exit']=float(n.op=='through')
            out[a.key]=gei.residual('mask' if k=='exit' else 'depth',y,values.get(k),s)
        return out
    def fit(self,p):
        r=list(self.measure(p,self.fit_rows).values())
        return r,tuple(n.op for n in p),np.empty((len(r),0))
    audit_residual=measure
    def witness(self,previous,changed,label,rows):
        name=next(n.name for n,m in zip(previous,changed) if n.op!=m.op)
        return [a.key for a in rows if a.owner==name and self.obs[a.key][0]=='exit']
    def audit(self,p):
        if self.scorer is None:
            raise ValueError('missing external score')
        return self.measure(p,self.audit_rows),self.scorer(p,self.audit_rows)

def scad(p):
    if not Plate(([],[]),{},'export').valid(p):
        raise ValueError('invalid')
    lines=['$fn=128;', 'difference() {','  cube([40,30,8]);']
    for n in p[1:]:
        x,y=centres[n.name]
        a=dict(n.args)
        z=8-a['depth'] if n.op=='blind' else -.01
        lines.append(f"  translate([{x},{y},{z}]) cylinder(h={8.01-z},r={a['radius']}); // {n.name}")
    return '\n'.join(lines+['}'])+'\n'

def fixture():
    rows=[]
    obs={}
    for group in ['fit','audit']:
        part=[]
        for i,(owner,k,y) in enumerate([('A','radius',4.),('A','exit',1.),('B','radius',2.),('plate','width',40.)]):
            key=group+str(i)
            view=group+('back' if k=='exit' else 'front')
            part.append(gei.Atom(key,view,view,owner,key,'mask' if k=='exit' else 'depth',1.))
            obs[key]=(k,y,1.)
        rows.append(part)
    host=Plate(rows,obs,'analytic-fixture-v1')
    host.direct_keys=frozenset(obs)
    return host

if __name__=='__main__':
    db=Ledger('events.sqlite',initial)
    result,p=solve(db,fixture(),'A',example)
    print(result,p)
    if result=='proposal':
        Path('proposal.scad').write_text(scad(p))
    print('Committed head:',db.current())
    db.db.close()
