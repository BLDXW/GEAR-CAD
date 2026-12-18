"""Trusted measurement layer for the plate/vertical-hole host only."""
from math import isfinite

def supported(host,rows,name):
    values={}
    trusted=getattr(host,'direct_keys',frozenset())
    for a in rows:
        if a.owner!=name or a.key not in trusted: continue
        for k,y,s in getattr(host,'extra_measurements',{}).get(a.key,()):
            if k in ('x','y') and isfinite(y) and isfinite(s) and s>0:
                values.setdefault(k,[]).append((y,s))
        k,y,s=host.obs[a.key]
        if not (isfinite(y) and isfinite(s) and s>0): continue
        values.setdefault(k,[]).append((y,s))
    out={}
    for k,vs in values.items():
        if k=='exit':
            if all(v==1 for v,_ in vs): out['op']='through'
            elif all(v==0 for v,_ in vs): out['op']='blind'
            continue
        if k not in ('radius','depth','x','y','height','width','length'): continue
        lo=max(v-s for v,s in vs)
        hi=min(v+s for v,s in vs)
        if lo<=hi: out[k]=(lo,hi)
    if out.get('op')!='blind': out.pop('depth',None)
    return out

def matches(rule,x):
    if isinstance(rule,str): return rule==x
    return bool(rule and type(x) in (int,float) and isfinite(x) and rule[0]<=x<=rule[1])

def initial_claims(host,proposed):
    """Untrusted AI observations in a non-executable flat field schema."""
    allowed={}
    for name in sorted({a.owner for a in host.fit_rows}):
        fields=supported(host,host.fit_rows,name)
        result={}
        for k in ('radius','op','depth','x','y') if name!='plate' else ('width','length','height'):
            value=proposed.get(name,{}).get(k)
            result[k]=value if matches(fields.get(k),value) else None
        if name!='plate' and result['op']!='blind': result['depth']=None
        allowed[name]=result
    return allowed

def permits(host,rows,old,new,template=False):
    if old.name!=new.name or old.parents!=new.parents: return False
    rules=supported(host,rows,old.name)
    a,b=dict(old.args),dict(new.args)
    if len(a)!=len(old.args) or len(b)!=len(new.args): return False
    if old.op!=new.op:
        if not matches(rules.get('op'),new.op): return False
    for k in a.keys()|b.keys():
        if k in a and k in b and a[k]==b[k]: continue
        if k=='depth' and k not in b and old.op=='blind' and new.op=='through': continue
        if k not in b or k not in rules: return False
        if template or k not in a:
            if not matches(rules[k],b[k]): return False
        elif not matches(rules[k],b[k]):
            lo,hi=rules[k]
            if not (a[k]<b[k]<lo or hi<b[k]<a[k]): return False
    return True

def initial_program(host,proposed):
    """Only create fully supported plate programs. Otherwise return a partial record."""
    from eac import Node
    claims=initial_claims(host,proposed)
    if set(claims)!=set(proposed) or 'plate' not in claims: return claims,None
    nodes=[]
    for name in ['plate']+sorted(set(claims)-{'plate'}):
        a=claims[name].copy()
        op='box' if name=='plate' else a.pop('op')
        if op=='through': a.pop('depth')
        if op is None or None in a.values(): return claims,None
        nodes.append(Node(name,op,tuple(a.items()),() if name=='plate' else ('plate',)))
    p=tuple(nodes)
    try:
        return claims,p if host.valid(p) else None
    except (ValueError,RuntimeError):
        return claims,None
