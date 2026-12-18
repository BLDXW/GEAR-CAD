"""Bounded coordinate search on fit views. Audit the selected candidate once."""
import json
from pathlib import Path
from copy import deepcopy
import numpy as np
import cadquery as cq
from solid09 import build,mesh,render,png
from image_io import read_image
from vista import compare,gate

def save(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def load_views(path,scene):
    views={'fit':[],'audit':[]}
    groups={}
    seen=set()
    for v in scene['views']:
        split=v['split']
        group=str(v['group'])
        if groups.setdefault(group,split)!=split: raise ValueError('group leakage')
        name=(Path(path).parent/v['image']).resolve()
        if name in seen: raise ValueError('reused image')
        seen.add(name)
        im=read_image(name,0)
        mask=read_image(Path(path).parent/v['mask'],0)
        if im is None or mask is None or mask.shape!=im.shape or not mask.any():
            raise ValueError('bad image/mask '+str(name))
        h,w=im.shape
        if (v.get('height',h),v.get('width',w))!=(h,w): raise ValueError('resolution mismatch')
        v.update(height=h,width=w)
        R,K=np.array(v['R'],float),np.array(v['K'],float)
        if (R.shape!=(3,3) or K.shape!=(3,3) or not np.isfinite(K).all()
            or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0
            or not np.allclose(K[2],[0,0,1]) or min(K[0,0],K[1,1])<=0
            or not np.isfinite(np.asarray(v['t'],float).reshape(3)).all()):
            raise ValueError('invalid camera')
        views[split].append((v,mask>0,np.where(mask>0,im/255.,0)))
    if any(not x for x in views.values()): raise ValueError('need separate fit and audit views')
    return views

def scores(body,views):
    tris=mesh(body)
    out=[]
    for v,mask,gray in views:
        im=render(tris,v)
        if not im.any(): raise ValueError('empty projection')
        out.append(compare(mask,gray,im>0,im/255.))
    return out

def run(path,out,provider=None):
    out=Path(out)
    out.mkdir()
    scene=json.loads(Path(path).read_text(encoding='utf8'))
    views=load_views(path,scene)
    if 'initial' not in scene:
        raise ValueError('Expected registered.json with initial features or scene.json with a sibling plan.json')
    original=scene['initial']
    body=build(original)
    best=original
    fit=scores(body,views['fit'])
    report=dict(fit_before=fit,changes=[],audit=[])
    steps=scene.get('steps',{})
    locked=set(scene.get('locked',[]))
    editable={f['id']+'.'+k for f in original if f['id'] not in locked for k in f['p']}
    if not set(steps)<=editable: raise ValueError('Unknown or locked field in steps')
    report.update(errors=[],ai_rounds=[])
    for field,step in steps.items():
        if type(step) not in (int,float) or not 0<step<1e6: raise ValueError('bad step '+field)
    for level in range(3):
        for field,step in steps.items():
            key,attr=field.rsplit('.',1)
            base=best
            for sign in (-1,1):
                trial=deepcopy(base)
                p=next(f['p'] for f in trial if f['id']==key)
                p[attr]+=sign*step/(2**level)
                try: trial_scores=scores(build(trial),views['fit'])
                except (ValueError,RuntimeError): continue
                if sum(x['score'] for x in trial_scores)>sum(x['score'] for x in fit)+1e-8:
                    best,fit=trial,trial_scores
                    report['changes'].append([field,p[attr]])
    if provider and steps:
        for turn in range(3):
            if min(v['score'] for v in fit)>=.995:break
            # Numeric moves take priority. Ask only after a local stall.
            moved=False
            for field,step in steps.items():
                key,attr=field.rsplit('.',1)
                for sign in (-1,1):
                    trial=deepcopy(best)
                    p=next(f['p'] for f in trial if f['id']==key)
                    p[attr]+=sign*step/8
                    try: trial_scores=scores(build(trial),views['fit'])
                    except (ValueError,RuntimeError): continue
                    if sum(v['score'] for v in trial_scores)>sum(v['score'] for v in fit)+1e-8:
                        best,fit=trial,trial_scores
                        report['changes'].append([field,p[attr]])
                        moved=True
                        break
            if moved:continue
            req=dict(task='Return JSON {"delta":{"id.parameter": signed_mm}}. Only listed fields, max 4 steps each. Empty delta stops. Image pairs: observed, predicted.',
                     features=deepcopy(best),steps=steps,fit=fit,previous=report['ai_rounds'])
            tris=mesh(build(best))
            images=[]
            for v,_,gray in views['fit']:
                images.extend([png((gray*255).astype('uint8')),png(render(tris,v))])
            try:
                answer=provider(req,images)
                delta=answer['delta']
                if not isinstance(delta,dict) or not set(delta)<=set(steps):raise ValueError('invalid fields')
                if not delta:break
                trial=deepcopy(best)
                for field,d in delta.items():
                    if type(d) not in (int,float) or not abs(d)<=4*steps[field]:raise ValueError('invalid delta')
                    key,attr=field.rsplit('.',1)
                    next(f['p'] for f in trial if f['id']==key)[attr]+=d
                proposed=scores(build(trial),views['fit'])
                improved=sum(v['score'] for v in proposed)>sum(v['score'] for v in fit)+1e-8
                report['ai_rounds'].append(dict(delta=delta,improved=improved))
                if improved:best,fit=trial,proposed
            except Exception as exc:
                report['errors'].append('AI proposal failed: '+type(exc).__name__)
                break
    report['fit_candidate']=fit
    result=original
    status='baseline' if not steps else 'no_improvement'
    if best!=original:
        before=scores(body,views['audit'])
        try: after=scores(build(best),views['audit'])
        except ValueError:
            after=[dict(score=0.,invalid=True) for _ in before]
        records=[dict(group=v['group'],before=b,after=a) for (v,_,_),b,a in zip(views['audit'],before,after)]
        report['audit']=records
        if not any(a.get("invalid") for a in after) and gate(records): result,status=best,'accept'
        else: status='rollback'
    final_fit=fit if status=='accept' else report['fit_before']
    report['final_score']=float(np.mean([v['score'] for v in final_fit]))
    shape=build(result)
    step=out/'result.step'
    cq.exporters.export(shape,str(step))
    restored=cq.importers.importStep(str(step)).val()
    if not restored.isValid() or not np.isclose(restored.Volume(),shape.Volume(),rtol=1e-6):
        raise ValueError('STEP verification failed')
    report.update(status=status,volume_mm3=shape.Volume(),features=result)
    save(out/'report.json',report)
    return report
