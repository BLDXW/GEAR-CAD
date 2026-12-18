"""EAC 0.3. One target per transaction. Host callbacks are trusted, AI is not."""
from dataclasses import dataclass, asdict, replace
import hashlib, json, sqlite3
import numpy as np
import gei as g
from routing import shortlist,verify_cue

def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)

@dataclass(frozen=True)
class Node:
    name: str
    op: str
    args: tuple = ()  # ordered tuple of (name, value)
    parents: tuple = ()

def dump(p):
    return encode([asdict(n) for n in p])

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def rev(p):
    return digest(dump(p))

def closure(p, target):
    seen, affected = set(), set()
    for n in p:
        if not n.name or n.name in seen or not set(n.parents)<=seen:
            raise ValueError('DAG')
        if len(dict(n.args))!=len(n.args) or any(type(v) not in (float,int) for _,v in n.args):
            raise ValueError('args')
        g.finite(list(dict(n.args).values()))
        if n.name==target or affected.intersection(n.parents):
            affected.add(n.name)
        seen.add(n.name)
    if not affected:
        raise ValueError('target')
    return sorted(affected)

class Ledger:
    def __init__(self, path, initial):
        self.db=sqlite3.connect(path, isolation_level=None)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS head(id INTEGER PRIMARY KEY, rev TEXT, body TEXT);
        CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, body TEXT);
        CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS spent(audit TEXT PRIMARY KEY);
        """)
        self.db.execute('INSERT OR IGNORE INTO head VALUES(1,?,?)',(rev(initial),dump(initial)))

    def current(self):
        data=json.loads(self.db.execute('SELECT body FROM head').fetchone()[0])
        return tuple(Node(x['name'],x['op'],tuple(map(tuple,x['args'])),tuple(x['parents'])) for x in data)

    def log(self, **event):
        self.db.execute('INSERT INTO events(body) VALUES(?)',(encode(event),))

    def reserve_request(self,key):
        return self.db.execute('INSERT OR IGNORE INTO requests VALUES(?)',(key,)).rowcount==1

    def claim(self, audit_id):
        return self.db.execute('INSERT OR IGNORE INTO spent VALUES(?)',(audit_id,)).rowcount==1

    def commit(self, old, p, **event):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            ok=self.db.execute('UPDATE head SET rev=?,body=? WHERE rev=? AND id=1',
                               (rev(p),dump(p),old)).rowcount==1
            self.log(**event,result='accept' if ok else 'stale')
            self.db.commit()
            return ok
        except BaseException:
            self.db.rollback()
            raise

@dataclass(frozen=True)
class Policy:
    tol: float
    noise: float
    radius: float
    gain: float
    margin: float
    guard: float
    vista_tol: float
    cap: float
    h: float
    stability: float
    rounds: int=4
    width: int=3
    backtracks: int=3
    renders: int=100
    tokens: int=0

def distinguish(rows, fields, costs, budget, noise, target):
    """Greedy max uncovered pairs per credit. Only target samples may justify a crop."""
    names=sorted(fields)
    w=g.weights(rows)
    pairs={(a,b) for i,a in enumerate(names) for b in names[i+1:]}
    selected=[]
    used=set()
    while pairs:
        choices=[]
        for v in sorted({x.view for x in rows if x.owner==target}):
            ix=[i for i,x in enumerate(rows) if x.view==v and x.owner==target]
            group=rows[ix[0]].group
            if group in used or v not in costs or costs[v]>budget:
                continue
            if type(costs[v]) is not int or costs[v]<=0:
                raise ValueError('cost')
            covers={(a,b) for a,b in pairs if
                    np.linalg.norm(np.sqrt(w[ix])*(fields[a]-fields[b])[ix])>noise}
            if covers:
                choices.append((len(covers)/costs[v],v,group,covers))
        if not choices:
            return []
        _,v,group,covers=max(choices)
        pairs-=covers
        budget-=costs[v]
        selected.append(v)
        used.add(group)
    return selected

def prioritize(p,rows,residuals,allowed,protected=()):
    """Fit-only triage. Scores are not probabilities of fault."""
    w=g.weights(rows)
    r=g.finite(residuals)
    if r.shape!=w.shape:
        raise ValueError('dimensions')
    ranking=[]
    for name in sorted(set(allowed)-set(protected)):
        scope=set(closure(p,name))
        own=np.array([a.owner==name for a in rows])
        if not own.any():
            continue
        influence=np.array([a.owner in scope for a in rows])
        energy=float(np.average(r[own]**2,weights=w[own]))
        risk=1+len(scope.intersection(protected))
        ranking.append((energy/risk,float(w[influence]@(r[influence]**2)),name))
    return sorted(ranking,reverse=True)

def solve(store, host, target, cfg, *, audit_id=None, proposer=None, costs=None, overhead=0):
    """host.fit(p) -> (residual, signature, nuisance); host.audit(p) -> (map, vista).
    host.bounds(node) -> {arg:(lower,upper,scale)}. host.options(p,target) -> {label:Node}.
    """
    from visibility import permits,supported
    base=store.current()
    root=rev(base)
    fit=tuple(host.fit_rows)
    scope=closure(base,target)
    if target in getattr(host,'locked',()):
        return 'locked',base
    count=credits=0
    meta=dict(root=root,target=target,scope=scope,context=host.context,policy=asdict(cfg))
    def record(result, **kw):
        store.log(**meta,result=result,renders=count,credits=credits,**kw)
    def end(reason,p=base):
        record(reason,candidate=rev(p))
        return reason,p
    if min(g.finite([cfg.tol,cfg.noise,cfg.radius,cfg.gain,cfg.cap,cfg.h,cfg.stability]))<=0 or min(
        g.finite([cfg.margin,cfg.guard,cfg.vista_tol]))<0:
        raise ValueError('policy')
    if any(type(k)!=int or k<0 for k in (cfg.tokens,cfg.rounds,cfg.width,cfg.backtracks,cfg.renders,overhead)) or not cfg.width:
        raise ValueError('budget')
    w=g.weights(fit)
    owners={a.owner for a in fit}
    if target not in owners or any(len({a.group for a in fit if a.view==v})!=1 for v in {a.view for a in fit}):
        return end('coverage')
    rights=supported(host,fit,target)
    if not rights: return end('unknown')
    record('field_access',supported_fields=sorted(rights))
    masks={f:np.array([a.owner==f for a in fit]) for f in owners}
    idx=next(i for i,n in enumerate(base) if n.name==target)
    def edit(p,n):
        if (n.name,n.parents)!=(target,p[idx].parents):
            raise ValueError('scope')
        return p[:idx]+(n,)+p[idx+1:]
    def check(p):
        if closure(p,target)!=scope or edit(base,p[idx])!=p or not host.valid(p):
            raise ValueError('contract')
        for n in p:
            for k,(lo,hi,s) in host.bounds(n).items():
                if not (s>0 and lo<=dict(n.args)[k]<=hi):
                    raise ValueError('bounds')
    class Exhausted(Exception): pass
    def render(p,need_modes=True):
        nonlocal count
        if count>=cfg.renders:
            raise Exhausted
        count+=1
        check(p)
        r,sig,N=host.fit(p)
        r,N=g.finite(r),g.finite(N)
        if r.shape!=w.shape or N.ndim!=2 or len(N)!=len(w):
            raise ValueError('dimension')
        if camera is not None and need_modes:
            if N.shape[1]: raise ValueError('duplicate nuisance model')
            from ba import camera_modes
            def predict(R,t):
                nonlocal count
                if count>=cfg.renders: raise Exhausted
                count+=1
                y,signature=host.fit_camera(p,R,t)
                if signature!=sig: raise ValueError('unstable visibility')
                return g.finite(y)
            if not np.allclose(predict(camera['R'],camera['t']),r):
                raise ValueError('camera mismatch')
            N=camera_modes(camera,predict)
        return r,sig,N
    def loss(r):
        return np.minimum(abs(r),cfg.cap)
    def score(r):
        return float(w@loss(r))
    def delta(a,b,f):
        m=masks[f]
        return float(np.average((loss(a)-loss(b))[m],weights=w[m]))
    def improves(a,b):
        return (score(a)-score(b)>cfg.margin and delta(a,b,target)>cfg.margin and
                all(delta(a,b,f)>=-(0 if f in getattr(host,'locked',()) else cfg.guard) for f in owners))
    diag={k:getattr(cfg,k) for k in ('tol','noise','radius','gain')}
    camera=getattr(host,'camera_state',None)
    if camera is not None:
        diag['prior']=float(host.camera_prior)
        if not np.isfinite(diag['prior']) or diag['prior']<=0: return end('invalid_prior')
    def model(p,data):
        r,sig,N=data
        n=p[idx]
        bounds=host.bounds(n)
        keys=[k for k in bounds if k in rights]
        def step(x):
            args=dict(n.args)
            for k,d in zip(keys,x):
                args[k]=float(args[k]+d*bounds[k][2])
            return edit(p,replace(n,args=tuple(args.items())))
        def calc(x):
            if not np.any(x):
                return r,sig
            return render(step(x),False)[:2]
        h=np.full(len(keys),float(cfg.h))
        J=g.linearize(calc,np.zeros(len(keys)),h)[1]
        K=g.linearize(calc,np.zeros(len(keys)),h/2)[1]
        if np.linalg.norm(J-K)>cfg.stability*max(cfg.tol,np.linalg.norm(K)):
            raise ValueError('derivative')
        if getattr(host,'information_log',None) is not None:
            from information import assess
            report=assess(keys,K,data[2],w,diag.get('prior',0.),cfg.tol,host.minimum)
            host.information_log.append(report)
            record('information',diagnosis=report)
            if report['unresolved']:
                raise ValueError('weak or confounded parameter block')
        return K,step
    def numeric(p,data,d,step):
        for j in range(cfg.backtracks+1):
            try:
                q=step(d*2.**(-j))
                out=render(q)
                if out[1]==data[1] and improves(data[0],out[0]):
                    return q,out
                record('step_rejected',parent=rev(p),trial=rev(q),halving=j)
            except (ValueError,ArithmeticError,RuntimeError) as exc:
                record('step_invalid',error=str(exc))
        return None
    try:
        start=render(base)
        best=base
        bestdata=start
        frontier=[(base,start)]
        seen={root}
        archive=[]
        steps={root:[]}
        for turn in range(cfg.rounds):
            pool=[]
            for p,data in frontier:
                r,sig,N=data
                def add(q,out,label):
                    nonlocal best,bestdata
                    if not permits(host,fit,base[idx],q[idx]):
                        record('unobserved_change')
                        return
                    key=rev(q)
                    ok=key not in seen and improves(r,out[0]) and improves(start[0],out[0])
                    record('pool' if ok else 'filtered',parent=rev(p),candidate=key,op=label,
                           body=dump(q),loss=score(out[0]),round=turn)
                    if ok:
                        steps[key]=steps[rev(p)]+([] if label is None else [(p,trials[label][0],label)])
                        seen.add(key)
                        pool.append((q,out))
                        archive.append((q,out))
                        if score(out[0])<score(bestdata[0]):
                            best,bestdata=q,out
                try:
                    J,step=model(p,data)
                    action,d=g.diagnose(fit,r,J,N,**diag)
                    record(action,parent=rev(p),loss=score(r),round=turn)
                    if action=='numeric':
                        ans=numeric(p,data,d,step)
                        if ans:
                            add(*ans,None)
                        continue
                    if action!='unknown':
                        continue
                    trials={}
                    for label,n in sorted(host.options(p,target).items()):
                        try:
                            if not permits(host,fit,p[idx],n,True):
                                record('unsupported_template',op=label)
                                continue
                            q=edit(p,n)
                            if rev(q) not in seen and all(q!=x[0] for x in trials.values()):
                                trials[label]=(q,render(q))
                        except (ValueError,RuntimeError,ArithmeticError) as exc:
                            record('invalid_template',op=label,error=str(exc))
                    contrasts={k:t[1][0]-r for k,t in trials.items()}
                    action,labels=g.diagnose(fit,r,J,N,contrast=contrasts,**diag)
                    if action!='local_AI':
                        record('no_contrast')
                        continue
                    ready={}
                    for k in labels:
                        q,out=trials[k]
                        try:
                            K,move=model(q,out)
                            act,z=g.diagnose(fit,out[0],K,out[2],**diag)
                            if act=='numeric':
                                ans=numeric(q,out,z,move)
                                if ans:
                                    q,out=ans
                            if improves(r,out[0]) and improves(start[0],out[0]):
                                ready[k]=(q,out)
                        except (ValueError,RuntimeError,ArithmeticError) as exc:
                            record('refit_invalid',op=k,error=str(exc))
                            ready.clear()
                            break
                    if not ready:
                        record('no_valid_refit')
                        continue
                    # Default: each standardized observation may move by cfg.noise.
                    bounds=getattr(host,'uncertainty',None)
                    eps=np.array([bounds[a.key] if bounds is not None else cfg.noise for a in fit])
                    if '__base__' in ready:
                        raise ValueError('reserved action')
                    values={k:o[0] for k,(_,o) in ready.items()}
                    values['__base__']=r
                    modes=None
                    if camera is not None:
                        modes={k:o[2] for k,(_,o) in ready.items()}
                        modes['__base__']=N
                    live,gaps=shortlist(values,eps,w,cfg.cap,cfg.margin,modes,
                                        getattr(host,'camera_radius',1.))
                    record('robust_comparison',live=live,gaps=gaps)
                    if len(live)==1:
                        choice=live[0]
                        record('math_only',choice=choice)
                    else:
                        programs={k:(p if k=='__base__' else ready[k][0]) for k in live}
                        # The host supplies only previously unused, visible fit cues.
                        provider=getattr(host,'cue_plan',None)
                        if provider is None:
                            record('unknown_need_observation')
                            continue
                        plan=provider(target,dict(programs))
                        views={a.view for a in fit if a.owner==target}
                        sources={a.source for a in fit}|{a.source for a in host.audit_rows}
                        def legal(c):
                            return (isinstance(c,str) and plan[c]['view'] in views and
                                    plan[c]['source'] not in sources and plan[c]['visible'] is True
                                    and plan[c]['discriminating'] is True)
                        ids=sorted(c for c in plan if legal(c))
                        limit=getattr(host,'cue_limit',0)
                        if not ids or type(limit)!=int or limit<=0:
                            record('no_usable_cue')
                            continue
                        if len(ids)>limit:
                            # Use AI only for bounded search, never for a geometric verdict.
                            if proposer is None:
                                record('need_locator')
                                continue
                            vlist=sorted({plan[c]['view'] for c in ids})
                            if not costs or any(type(costs.get(v))!=int or costs[v]<=0 for v in vlist):
                                record('missing_cost')
                                continue
                            cost=overhead+sum(costs[v] for v in vlist)
                            if credits+cost>cfg.tokens:
                                record('insufficient_views_or_budget')
                                continue
                            req=dict(revision=rev(p),feature=target,
                                     images={v:host.crop(v,target) for v in vlist},
                                     regions={c:[plan[c]['view'],plan[c]['roi']] for c in ids},
                                     instruction='Locate one visible discriminating region or abstain. Return revision,feature,region only.')
                            key=digest(encode([host.context,req]))
                            if not store.reserve_request(key):
                                record('repeated_request')
                                continue
                            credits+=cost
                            record('request',request_id=key,views=vlist)
                            ans=proposer(json.loads(encode(req)))
                            if not (isinstance(ans,dict) and set(ans)=={'revision','feature','region'}
                                    and ans['revision']==rev(p) and ans['feature']==target and ans['region'] in ids):
                                record('abstain_or_invalid')
                                continue
                            ids=[ans['region']]
                        else:
                            record('direct_measurement',regions=ids)
                        found=set()
                        for c in ids:
                            if count>=cfg.renders:
                                raise Exhausted
                            count+=1
                            k=verify_cue(host.measure_cue(c,dict(programs)),programs)
                            record('cue_checked',region=c,choice=k)
                            if k is not None:
                                found.add(k)
                        if len(found)!=1:
                            record('cue_unresolved')
                            continue
                        choice=found.pop()
                    if choice!='__base__':
                        add(*ready[choice],choice)

                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    record('blocked',error=str(exc))
            frontier=sorted(pool,key=lambda t:(score(t[1][0]),rev(t[0])))[:cfg.width]
            if not frontier:
                break
        if any(item["unresolved"] for item in getattr(host,"information_log",[])):
            return end("unknown")
        if best==base:
            return end('unchanged')
        if any(q[idx].op!=best[idx].op and abs(score(t[0])-score(bestdata[0]))<=cfg.margin
               for q,t in archive):
            return end('ambiguous')
        if not audit_id:
            return end('proposal',best)
        audit=tuple(host.audit_rows)
        g.weights(audit)
        if any({getattr(a,k) for a in audit}&{getattr(a,k) for a in fit}
               for k in ('view','group','source','key')) or not owners<={a.owner for a in audit}:
            return end('split_or_coverage')
        changes=steps[rev(best)]
        if count+2+2*len(changes)>cfg.renders:
            return end('budget')
        if not store.claim(audit_id):
            return end('audit_spent')
        def evaluate(old,patch):
            nonlocal count
            check(best)
            if not permits(host,fit,base[idx],best[idx]) or not permits(host,audit,base[idx],best[idx]):
                raise ValueError('missing or conflicting field evidence')
            for previous,changed,label in changes:
                # Separately require observable support for each structural transition.
                keys=set(host.witness(previous,changed,label,audit))
                region=[a for a in audit if a.key in keys and a.owner==target]
                if not keys or len(region)!=len(keys):
                    raise ValueError('no structural witness')
                count+=2
                left=host.audit_residual(previous,audit)
                right=host.audit_residual(changed,audit)
                def cost(z):
                    return cfg.cap if z is None else min(abs(float(g.finite(z))),cfg.cap)
                if g.weights(region)@np.array([cost(left[a.key])-cost(right[a.key]) for a in region])<=cfg.margin:
                    raise ValueError('unsupported transition')
            count+=2
            oldr,before=host.audit(base)
            newr,after=host.audit(best)
            for f in getattr(host,'locked',()):
                region=[a for a in audit if a.owner==f]
                if not region:
                    raise ValueError('locked coverage')
                def penalty(v):
                    return cfg.cap if v is None else min(abs(float(g.finite(v))),cfg.cap)
                if g.weights(region)@np.array([penalty(oldr[a.key])-penalty(newr[a.key]) for a in region])<0:
                    raise ValueError('locked regression')
            return rev(best),dict(old=oldr,new=newr,before=before,after=after,valid=True,in_scope=True)
        _,result=g.transact(root,dict(revision=root,feature=target),fit_groups={a.group for a in fit},
            audit=audit,evaluate=evaluate,target=target,margin=cfg.margin,guard=cfg.guard,
            vista_tol=cfg.vista_tol,cap=cfg.cap,vista_eps=getattr(host,'vista_eps',0.))
        if result=='rollback:vista' and getattr(host,'score_mode',None)=='surface_iou':
            result='rollback:surface_iou'
        if result!='accept':
            return end(result)
        if store.commit(root,best,**meta,candidate=rev(best),renders=count,credits=credits):
            return 'accept',best
        return 'stale',store.current()
    except Exhausted:
        return end('budget')
    except Exception as exc:
        record('error',error=type(exc).__name__)
        return 'error',store.current()
