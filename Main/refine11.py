"""GEAR 1.1: evidence-authorized continuous refinement and one-shot audited commit.
Native host for a rectangular stock with vertical bores or mixed axial channels. Structural alternatives
remain outside this host: no automatic topology edits or AI guesses are authorized.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import cadquery as cq
import cv2
from solid09 import build
from gei import Atom,weights
from information import reduced
from eac import Node,Ledger,rev,closure
from evidence11 import BoxBores,ChannelStock,Observation,ResidualFrame,Unsupported,metrics,SCALE,basis

def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def nodes(p):
    return tuple(Node(f['id'],f['op']+('_'+f['axis'] if f.get('axis','z')!='z' else ''),tuple(sorted(f['p'].items())),() if j==0 else (p[j-1]['id'],)) for j,f in enumerate(p))

def verified_step(p,path):
    solid=build(p);cq.exporters.export(solid,str(path));shape=cq.importers.importStep(str(path)).val()
    if not shape.isValid() or len(shape.Solids())!=1 or not np.isclose(shape.Volume(),solid.Volume(),rtol=1e-6):raise ValueError('STEP verification failed')
    return float(shape.Volume())

def support_stage(views,model,q,free,mode_tol=.05):
    atoms=[];rows=[];ys=[]
    for i,v in enumerate(views):
        for a,y,j in v.supports():
            key=f'{i}:support:{j}';atoms.append(Atom(key,v.group,str(i),'stock',key,'mask',1.));rows.append(a);ys.append(y)
    info={'kind':'outer_support','rows':len(rows),'rank':0,'status':'unobserved','mode_tolerance':mode_tol,'unresolved_directions':[]};q=q.copy()
    if len(rows)<3:return q,False,info
    A=np.asarray(rows);y=np.asarray(ys);w=weights(atoms);sw=np.sqrt(w);eps=1.5*2*SCALE/max(v.w for v in views)
    b=sw*(y-A@np.r_[1.,q[:2]])
    # User locks are authoritative; check residual without reassigning it to children.
    if not free:
        ok=float(np.linalg.norm(b))<=1.5*eps;info.update(status='locked_supported' if ok else 'locked_unexplained',remaining_rms=float(np.linalg.norm(b)));return q,ok,info
    X=A[:,np.array(free)+1];M,_=reduced(X,np.empty((len(X),0)),w,0.,1e-10)
    U,s,V=np.linalg.svd(M,full_matrices=False);rk=s>1e-9;err=eps*(abs(U).T@sw);unc=np.divide(err,s,out=np.full_like(s,1e9),where=rk);obs=rk&(unc<=mode_tol);coef=U.T@b;active=obs&(abs(coef)>err)
    lost=[]
    for v in V[~obs]:d=np.zeros(len(q));d[free]=v;lost.append(d.tolist())
    info.update(rank=int(obs.sum()),singular_values=s.tolist(),mode_uncertainty=unc.tolist(),active=active.tolist(),noise_bound=eps,initial_rms=float(np.linalg.norm(b)),unresolved_directions=lost)
    if np.linalg.norm(b-U[:,rk]@(U[:,rk].T@b))>eps*1.05:info['status']='model_mismatch';return q,False,info
    if active.any():
        trial=q.copy();trial[free]+=V[active].T@(coef[active]/s[active])
        if not model.valid(trial):info['status']='constraint_blocked';return q,False,info
        q=trial
    rem=float(np.linalg.norm(sw*(y-A@np.r_[1.,q[:2]])));ok=rem<=1.5*eps
    info.update(remaining_rms=rem,status='resolved' if ok else 'partial_or_unknown_stock');return q,ok,info

def linear_permission(views,model,q,free,channel,calibrated,stock_modes=(),camera_prior=None):
    """Conditional information after elimination of camera modes. Fixed rows only.
    Mode precision is a provisional relative-dimension error bound; not calibrated VGGT uncertainty.
    """
    if not free:return [],{'channel':channel,'status':'locked','rank':0,'unresolved_directions':[]},0,None
    frame=ResidualFrame(views,q,channel);r=frame.residual(q);J=[];keys=[];count=1
    steps=.008 if channel=='inner' else .015
    for k in free:
        t=q.copy();u=q.copy();t[k]+=steps;u[k]-=steps
        if not model.valid(t) or not model.valid(u):continue
        c=(frame.residual(t)-frame.residual(u))/(2*steps);count+=2
        t[k]=q[k]+steps/2;u[k]=q[k]-steps/2
        z=(frame.residual(t)-frame.residual(u))/steps;count+=2
        # Raster derivatives can be noisy. Reject columns with unstable direction.
        if np.linalg.norm(c-z)>1.4*max(np.linalg.norm(c),np.linalg.norm(z),1e-9):continue
        J.append((c+z)/2);keys.append(k)
    if not keys:
        lost=[]
        for k in free:d=np.zeros(len(q));d[k]=1;lost.append(d.tolist())
        return [],{'channel':channel,'status':'unstable_or_no_columns','rank':0,'unresolved_directions':lost},count,None
    J=np.column_stack(J);N=[]
    if not calibrated:
        for i,v in enumerate(views):
            if v.camera!='pinhole':raise ValueError('uncalibrated orthographic cameras not supported')
            for k in range(7):
                h=.008;N.append((frame.residual(q,(i,k,h))-frame.residual(q,(i,k,-h)))/(2*h));count+=2
    camera_cols=len(N)
    for d in stock_modes:
        d=np.asarray(d,float);h=.008;t=q+h*d;u=q-h*d
        if not model.valid(t) or not model.valid(u):
            return [],{'channel':channel,'status':'unresolved_stock_boundary','rank':0},count,None
        N.append((frame.residual(t)-frame.residual(u))/(2*h));count+=2
    N=np.column_stack(N) if N else np.empty((len(r),0));prior=0.
    if camera_prior is not None and camera_cols:
        std=np.asarray(camera_prior,float)
        if std.shape!=(7,) or not np.isfinite(std).all() or np.any(std<=0):raise ValueError('camera_prior_std must be seven independently calibrated uncertainties')
        prior=np.diag(np.r_[np.tile(1/std,camera_cols//7),np.zeros(N.shape[1]-camera_cols)])
    A,Q=reduced(J,N,frame.w,prior,1e-6);pad=Q.shape[0]-len(r)
    def project_residual(a):
        b=np.r_[np.sqrt(frame.w)*frame.residual(a),np.zeros(pad)];return b-Q@(Q.T@b)
    b=np.r_[np.sqrt(frame.w)*r,np.zeros(pad)];b-=Q@(Q.T@b)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    threshold=1/.05 # standardized residual uncertainty -> normalized coordinate mode tolerance
    keep=s>threshold;gain=float(np.sum((U[:,keep].T@b)**2));basis=[]
    # Full-rank block: original coordinates are permitted, partial rank: only a span of directions.
    if keep.all():
        for k in keys:d=np.zeros(len(q));d[k]=1.;basis.append(d)
    else:
        for vk in V[keep]:d=np.zeros(len(q));d[keys]=vk;basis.append(d)
    lost=[]
    for vk in V[~keep]:d=np.zeros(len(q));d[keys]=vk;lost.append(d.tolist())
    for k in set(free)-set(keys):d=np.zeros(len(q));d[k]=1.;lost.append(d.tolist())
    info=dict(channel=channel,status='observable' if basis else 'unknown',rank=int(keep.sum()),fields=[model.fields[k] for k in keys],singular_values=s.tolist(),mode_threshold=threshold,mode_directions=[d.tolist() for d in basis],unresolved_directions=lost,projected_energy=float(b@b),explained_energy=gain,nuisance_columns=N.shape[1],stock_nuisance_columns=N.shape[1]-camera_cols,camera_prior_used=bool(camera_prior is not None and camera_cols),rows=len(r))
    return basis,info,count,project_residual

def numeric_search(items,model,q,directions,channel='inner',budget=260):
    q=q.copy();count=0;events=[]
    if not directions:return q,count,events
    for size,step,passes in ((96,.08,12),(160,.03,10),(256,.01,12),(256,.004,8)):
        views=[Observation(x,model,size) for x in items]
        def fun(a):
            nonlocal count
            count+=1
            if not model.valid(a):return 10.
            d=metrics(views,a)
            return 1-d['outer_iou'] if channel=='outer' else d['loss']
        val=fun(q)
        for _ in range(passes):
            changed=False
            for d in directions:
                if count+2>budget:return q,count,events
                a=d.copy();a[2::3]*=.5
                # Do not rescale a singular vector component-wise: preserves the observable span.
                if np.count_nonzero(d)>1:a=d.copy()
                best=(val,q)
                for sign in (-1,1):
                    t=q+sign*step*a;f=fun(t)
                    if f<best[0]-1e-7:best=(f,t)
                if best[0]<val-1e-7:val,q=best;changed=True
            if not changed:break
        events.append({'size':size,'loss':float(val),'evaluations':count})
    return q,count,events

def cluster_views(fi,au,model):
    # Separate close viewing directions into correlated evidence groups. Never let
    # a near-identical observation straddle fit/audit merely because its file differs.
    def geom(v):
        if v.get('projection','pinhole')=='orthographic':return basis(v['front'])[2],None
        R=np.asarray(v['R'],float);C=-R.T@np.asarray(v['t'],float);d=model.center-C;n=np.linalg.norm(d)
        if n<=1e-12:raise ValueError('camera at stock center')
        return d/n,C/model.width
    def close(a,b):
        u,x=geom(a);v,y=geom(b);return u@v>np.cos(np.deg2rad(5)) and (x is None or y is None or np.linalg.norm(x-y)<.12)
    if any(close(x,y) for x in fi for y in au):raise Unsupported('audit viewpoint too similar to fitting evidence')
    representatives=[]
    for v in fi:
        match=next((j for j,u in enumerate(representatives) if close(v,u)),None)
        if match is None:match=len(representatives);representatives.append(v.copy())
        v['group']='correlated_fit_'+str(match)
    return len(representatives)


def gate(base,candidate,audit_base,audit_candidate):
    # No aggregate-only acceptance. Each group and each protected geometry metric must
    # remain within its predeclared tolerance; fit must improve and audit must corroborate.
    if base['loss']-candidate['loss']<=.005:return False,'fit_not_significant'
    if audit_base['loss']-audit_candidate['loss']<=.001:return False,'audit_not_significant'
    for before,after in zip(base['views']+audit_base['views'],candidate['views']+audit_candidate['views']):
        if after['mask_iou']<before['mask_iou']-.005 or after['outer_iou']<before['outer_iou']-.005:return False,'protected_outline'
        if after['edge_error']>before['edge_error']+.002:return False,'protected_edges'
    return True,'accept'

def run(scene_path,out,provider=None):
    """Same native interface as refine09.run. Candidate is frozen before audit image IO."""
    scene=json.loads(Path(scene_path).read_text(encoding='utf-8-sig'));out=Path(out);out.mkdir();original=scene['initial'];start=time.monotonic()
    save(out/'initial.json',original);initial_volume=verified_step(original,out/'initial.step')
    report={'version':'1.1.0-preview','method':'adaptive11','status':'baseline','errors':[],'ai_rounds':[],'geometry_route':'continuous_only','structural_ai':'not_authorized_without_structural_host','fit_before':[],'fit_candidate':[],'audit':[],'final_score':0.,'features':original,'volume_mm3':initial_volume}
    base_nodes=nodes(original);db=Ledger(out/'transactions.sqlite',base_nodes);db.log(result='initial',revision=rev(base_nodes))
    result=original
    try:
        mixed=any(f.get('axis','z')!='z' for f in original)
        model=ChannelStock(original) if mixed else BoxBores(original)
        report['adapter']=type(model).__name__
        q0=model.q.copy()
        items=[];group_split={};seen=set();digests=set()
        for v0 in scene['views']:
            v=dict(v0);g=str(v['group']);sp=v['split'];
            if sp not in ('fit','audit') or group_split.setdefault(g,sp)!=sp:raise ValueError('fit/audit group leakage')
            for k in ('image','mask'):v[k]=str((Path(scene_path).parent/v[k]).resolve())
            if v['image'] in seen:raise ValueError('reused image')
            digest=hashlib.sha256(Path(v['image']).read_bytes()).hexdigest()
            if digest in digests:raise ValueError('duplicated image bytes')
            seen.add(v['image']);digests.add(digest);items.append(v)
        fi=[x for x in items if x['split']=='fit'];au=[x for x in items if x['split']=='audit']
        if not fi or not au:raise ValueError('fit and audit both required')
        cal=scene.get('camera_calibration','estimated')=='trusted'
        projections={x.get('projection','pinhole') for x in items}
        if len(projections)!=1:raise Unsupported('mixed projection')
        if projections=={'orthographic'} and not cal:raise Unsupported('orthographic mode requires known calibration')
        if scene.get('camera_prior_std') is not None and not scene.get('camera_prior_source'):raise ValueError('camera prior needs an independent calibration source')
        independent_groups=cluster_views(fi,au,model)
        # Preserve explicit user locks and prior scene lock fields. W, absolute datum and
        # cutter depths are gauge/dependent fields, not editable numerical parameters.
        locks=set(scene.get('locked_fields',[]));node_locks=set(scene.get('locked',[]));allowed=set(scene.get('editable_fields',model.fields));
        all_fields={f['id']+'.'+k for f in original for k in f['p']}
        if not locks<=all_fields or not allowed<=all_fields or not node_locks<={f['id'] for f in original}:raise ValueError('Unknown explicit lock or edit field')
        free=[k for k,f in enumerate(model.fields) if f not in locks and f.rsplit('.',1)[0] not in node_locks and f in allowed]
        dependent={original[0]['id']+'.z'}|{f['id']+'.'+k for f in original[1:] for k in ('z','h')}
        if locks&dependent or node_locks&{f['id'] for f in original[1:]}:free=[i for i in free if i!=1]
        if mixed and (locks or node_locks or 'editable_fields' in scene):
            # Face anchoring can move several dependent coordinates together.
            free=[i for i in free if i>=2]
        report['permission']={'gauge':original[0]['id']+'.w','editable_candidates':[model.fields[k] for k in free],'protected_fields':[x for i,x in enumerate(model.fields) if i not in free],'camera_calibration':scene.get('camera_calibration','estimated'),'independent_fit_groups':independent_groups,'dependency_closure':closure(base_nodes,original[0]['id'])}
        fit=[Observation(x,model,256) for x in fi];baseline=metrics(fit,q0);report['fit_before']=baseline['views'];q=q0.copy();stock_free=[i for i in free if i<2];local_free=[i for i in free if i>=2]
        if projections=={'orthographic'}:
            q,stock_ok,info=support_stage(fit,model,q,stock_free);stock_count=0;event=[]
        else:
            small=[Observation(x,model,144) for x in fi];directions,info,diag_count,project=linear_permission(small,model,q,stock_free,'outer',cal,camera_prior=scene.get('camera_prior_std'))
            q,stock_count,event=numeric_search(fi,model,q,directions,'outer',120);stock_count+=diag_count
            if project is not None and np.linalg.norm(project(q))>np.linalg.norm(project(q0))+1e-7:q=q0.copy();info['conditional_reject']=True
            # A remaining large envelope mismatch is not authorized to move local geometry.
            before=ResidualFrame(small,q,'outer');r=before.residual(q);stock_ok=float(np.sqrt(before.w@(r*r)))<=2.
            info['remaining_standardized_rms']=float(np.sqrt(before.w@(r*r)))
            info['status']='resolved' if stock_ok else 'partial_or_unknown_stock'
        report['stock_attribution']=info;report['stock_search']=event;report['stock_evaluations']=stock_count
        db.log(result='stock_attribution',diagnosis=info)
        if not stock_ok:report['local_permission']={'status':'blocked_unexplained_stock'};local_count=0;events=[]
        elif not local_free:report['local_permission']={'status':'no_editable_local_fields'};local_count=0;events=[]
        elif any(v.edge_coverage<12 for v in fit):report['local_permission']={'status':'insufficient_internal_edges'};local_count=0;events=[]
        else:
            parent=q.copy();directions,di,diag_count,project=linear_permission(fit,model,q,local_free,'inner',cal,stock_modes=info.get('unresolved_directions',[]),camera_prior=scene.get('camera_prior_std'));report['local_permission']=di
            q,local_count,events=numeric_search(fi,model,q,directions,'inner',260);local_count+=diag_count
            if project is not None:
                a,b=float(np.linalg.norm(project(parent))**2),float(np.linalg.norm(project(q))**2);di['conditional_energy_before']=a;di['conditional_energy_after']=b
                if b>=a-1e-7:q=parent;di['conditional_reject']=True
        report['local_search']=events;report['local_evaluations']=local_count;db.log(result='local_permission',diagnosis=report['local_permission'])
        # Avoid reconciling even a numerically identical plan by changing cutter geometry.
        candidate=model.program(q) if not np.allclose(q,q0,atol=1e-12,rtol=0) else original
        save(out/'candidate.json',candidate);candidate_volume=verified_step(candidate,out/'candidate.step')
        base_metric=baseline;fit_metric=metrics(fit,q);report['fit_candidate']=fit_metric['views'];report['candidate_parameters']=dict(zip(model.fields,q.tolist()));report['candidate_volume_mm3']=candidate_volume
        # Audit data is opened only after the candidate and revision are frozen.
        candidate_revision=rev(nodes(candidate));db.log(result='candidate_frozen',candidate=candidate_revision)
        audit=[Observation(x,model,256) for x in au];old=metrics(audit,q0);new=metrics(audit,q)
        report['audit']=[dict(group=x['group'],before=b,after=a) for x,b,a in zip(au,old['views'],new['views'])]
        ok,reason=gate(base_metric,fit_metric,old,new);aid=hashlib.sha256(''.join(hashlib.sha256(Path(x['image']).read_bytes()).hexdigest() for x in au).encode()).hexdigest()
        if not db.claim(aid):ok=False;reason='audit_spent'
        if candidate==original:ok=False;reason='no_authorized_improvement'
        if ok and db.commit(rev(base_nodes),nodes(candidate),target='continuous_parameter_block',audit_id=aid):
            result=candidate;report['status']='accept';report['final_score']=float(1-fit_metric['loss'])
        else:
            report['status']='rollback' if candidate!=original else 'no_improvement';report['final_score']=float(1-base_metric['loss']);db.log(result='rollback',reason=reason)
        report.update(audit_decision=reason,fit_metrics={'before':base_metric,'candidate':fit_metric},audit_metrics={'before':old,'candidate':new})
    except Unsupported as exc:
        report.update(status='unsupported',reason=str(exc));db.log(result='unsupported',reason=str(exc));save(out/'candidate.json',original)
    except (ValueError,RuntimeError,ArithmeticError,cv2.error) as exc:
        report.update(status='rollback',reason=str(exc));db.log(result='rollback',reason=str(exc))
    finally:
        import shutil
        if result==original:shutil.copy2(out/'initial.step',out/'result.step')
        else:shutil.copy2(out/'candidate.step',out/'result.step')
        report['features']=result;report['volume_mm3']=float(build(result).Volume());report['elapsed_seconds']=round(time.monotonic()-start,3);report['revision']=rev(nodes(result));save(out/'report.json',report);db.db.close()
    return report
