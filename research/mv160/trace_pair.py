"""Process-local observer of the pinned native function. No source files are patched."""
import inspect,time,contextlib,hashlib
import numpy as np
import direct12 as d

class Trace:
    def __init__(self,items,replay=None):
        self.ids={x['group'] for x in items if x['split']=='fit'}
        self.seen={}
        self.n=self.solves=self.builds=self.renders=0
        self.points=[]
        self.costs=[]
        self.replay=replay
        self.start=time.monotonic()
        self.freeze=False
        self.candidate=None

    def point(self,q,R,amb,events,selected=None,reason=None):
        if self.replay is not None:return
        self.points.append(dict(n=self.n,q=q.tolist(),R=R.tolist(),amb=bool(amb),
            source=selected.source if selected is not None else None,reason=reason,prior=getattr(self,'prior',None),
            seconds=time.monotonic()-self.start,solves=self.solves,builds=self.builds,
            renders=self.renders,events=len(events)))

    def restore(self,model):
        x=self.replay
        alt=d.ParametricCAD(x['source']) if x['source'] else None
        q=np.array(x['q'])
        return q,np.array(x['R']),x['amb'],alt,x['reason'],d.mesh((alt or model).build(q))

    def save(self,model,q,R,af,accepted):
        self.candidate=(model,q.copy(),R.copy(),af.tolist(),bool(accepted))

    @contextlib.contextmanager
    def installed(self):
        # These insertions are scoped to the fingerprinted 1.6.0 function.
        # No cached CAD text goes into compile/exec.
        original=d.refine
        code=inspect.getsource(original)
        def before(anchor,extra):
            nonlocal code
            if code.count(anchor)!=1:raise RuntimeError('incompatible 1.6.0 hook '+anchor)
            code=code.replace(anchor,extra+'\n'+anchor)
        point='_trace.point(q,R,pose_ambiguous,events)'
        before('    if _pose_seed is not None:', '    if not return_proposal:'+point)
        before('        for angle in (3.,1.):','        if not return_proposal:'+point)
        before('    pose_finished=time.monotonic()' if '    pose_finished=time.monotonic()' in code else '    # Estimated pinhole','            if not return_proposal:'+point)
        before('    for i in range(iterations):','    if not return_proposal:'+point)
        before('        if timed_out():convergence=', '        if not return_proposal:'+point)
        before("    events.append(dict(stage='probe_cost'",'    if not return_proposal:'+point)
        echo='    incumbent=(tris,R,final)' in code
        indent='            ' if echo else '        '
        before(indent+'coeff=U.T@rp',indent+'_trace.solves+=1')
        if echo:
            before('    incumbent=(tris,R,final)',"""
    if _trace.replay is not None and _trace.replay.get("source"):
        prior=_trace.replay["prior"]
        R=np.array(prior["R"])
        tris=mesh(model.build(np.array(prior["q"])))
        final=scores(fit,tris,R)
    if _trace.replay is None:
        _trace.prior=dict(q=q.tolist(),R=R.tolist())""")
        before('    audit_error=None',"""    if not return_proposal:
        if _trace.replay is not None:
            q,R,pose_ambiguous,selected,selected_reason,tris=_trace.restore(model)
            current_shape=(selected or model).build(q)
            final=scores(fit,tris,R)
        _trace.point(q,R,pose_ambiguous,events,selected,selected_reason)
        _trace.freeze=True""")
        before('    if not accepted:q=' if echo else '    if not accepted and not return_proposal:q=',"""    if not return_proposal:
        _trace.save(selected if selected is not None else model,q,R,af,accepted)""")
        namespace=dict(vars(d),_trace=self)
        exec(compile(code,'<instrumented 1.6.0 refine>','exec'),namespace)
        evaluate,build=d.View.evaluate,d.ParametricCAD.build
        def observe(v,tri,R,override=None):
            fitting=not self.freeze and v.v.get('group') in self.ids
            active=fitting and override is None
            previous=v.renders
            result=evaluate(v,tri,R,override)
            if fitting:self.renders+=v.renders-previous
            if active:
                key=(getattr(tri,"content_digest",None) or hashlib.sha256(np.ascontiguousarray(tri).tobytes()).digest(),np.asarray(R,dtype=float).tobytes())
                ids=self.seen.setdefault(key,set())
                if len(ids)<len(self.ids):
                    ids.add(v.v['group'])
                    if ids==self.ids:
                        self.n+=1
                        self.costs.append(dict(solves=self.solves,builds=self.builds,renders=self.renders,
                                               seconds=time.monotonic()-self.start))
            return result
        def count(model,q):
            if not self.freeze:self.builds+=1
            return build(model,q)
        try:
            d.View.evaluate=observe
            d.ParametricCAD.build=count
            d.refine=namespace['refine']
            yield self
        finally:
            d.refine=original
            d.View.evaluate=evaluate
            d.ParametricCAD.build=build

