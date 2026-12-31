"""Bounded optional AI proposal, deterministic local patch construction.
No arbitrary model-generated code. Paid call only through explicitly injected
provider and only after multi-view residual gate. Never inspect audit pixels.
"""
from __future__ import annotations
import json,math
import numpy as np
import cv2
from direct12 import valid,ParametricCAD,mesh,dist
from observation13 import view_loss

OPS={'cut_cylinder','add_cylinder','cut_box','add_box'}
def _numeric(v,shape=None):
    a=np.asarray(v,float)
    if shape is not None and a.shape!=shape or not np.isfinite(a).all():raise ValueError('invalid numeric patch')
    return a

def patch_source(code,shape,proposal):
    """Single local Boolean primitive. Position uses current source coordinates.
    Require known IDs and bounded size; reject unknown schema, not guess intent.
    """
    if not code:raise ValueError('a certified editable source is required for structural proposal')
    if not isinstance(proposal,dict) or proposal.get('op') not in OPS:raise ValueError('unsupported structural edit')
    op=proposal['op'];allowed={'op','face_id','center','reason'}|({'radius','length','axis'} if op.endswith('cylinder') else {'size'})
    if set(proposal)-allowed:raise ValueError('unexpected structural fields')
    c=_numeric(proposal.get('center'),(3,));bb=shape.BoundingBox();lo=np.array([bb.xmin,bb.ymin,bb.zmin]);hi=np.array([bb.xmax,bb.ymax,bb.zmax]);scale=max(hi-lo)
    if np.any(c<lo-.15*scale) or np.any(c>hi+.15*scale):raise ValueError('patch center outside local support')
    if op.endswith('cylinder'):
        r=float(proposal.get('radius'));h=float(proposal.get('length'));ax=_numeric(proposal.get('axis'),(3,));norm=np.linalg.norm(ax)
        if not (.002*scale<=r<=.22*scale and .002*scale<=h<=1.2*scale and abs(norm-1)<.03):raise ValueError('invalid local cylindrical dimensions')
        ax=ax/norm;org=c-h/2*ax
        primitive=f'cq.Solid.makeCylinder({r!r},{h!r},{tuple(float(x) for x in org)!r},{tuple(float(x) for x in ax)!r})'
    else:
        d=_numeric(proposal.get('size'),(3,))
        if np.any(d<.002*scale) or np.any(d>.60*scale):raise ValueError('invalid local box dimensions')
        primitive=f'cq.Workplane("XY").box({float(d[0])!r},{float(d[1])!r},{float(d[2])!r}).translate({tuple(float(x) for x in c)!r}).val()'
    # Model code may return Workplane or Shape. All final patch templates use
    # Shape operations. Interpreter source exports no exec/eval from AI.
    # Use source's result.val only if the admitted interpreter type is a WP.
    from cadquery_safe import GeometryInterpreter
    import cadquery as cq
    vm=GeometryInterpreter();vm.run(code)
    start='result.val()' if isinstance(vm.vars['result'],cq.Workplane) else 'result'
    method='cut' if op.startswith('cut') else 'fuse'
    return code.rstrip()+f'\ngear_patch = {primitive}\nresult = {start}.{method}(gear_patch)\n'

def localized_edit(frame,old,new,R,route,face_id=None):
    """Local Boolean edit and pixel support check. Require a meaningful
    bounded set change, aligned with observed mismatch in independent groups.
    No audit access. No source/feature semantic causation is claimed.
    """
    valid(old);valid(new)
    if not route.get('eligible'):return False,{'reason':'route_not_eligible'}
    faces={x['face']:set(x['groups']) for x in route.get('localized_faces',[])}
    if face_id is not None and face_id not in faces:return False,{'reason':'unlocalized_face'}
    try:
        added=new.cut(old).Volume();removed=old.cut(new).Volume();fraction=float((added+removed)/max(old.Volume(),1e-8))
    except Exception:return False,{'reason':'difference_unavailable'}
    if not (.00001<fraction<=.25):return False,{'reason':'edit_not_local','changed_volume_fraction':fraction}
    t=mesh(new);per=[];groups=set()
    for i,(v,o) in enumerate(zip(frame.views,frame.observations)):
        state=v.evaluate(t,R);score,m,inner=state['merit'],state['mask'],state['inner'];old_mask=o['mask'];old_edge=o['inner']
        # Same local mismatch channels as frame. Inner edges need observation.
        dm=old_mask^m;de=old_edge^inner
        residual_mask=(old_mask^o['observed'])
        residual_edge=((old_edge&(dist(o['observed_inner'])>2))|(o['observed_inner']&(dist(old_edge)>2))) if o['observed_inner'].any() else np.zeros_like(de)
        if not o['observed_inner'].any():de=np.zeros_like(de)
        depth_support=np.zeros_like(dm);depth_footprint=np.zeros_like(dm)
        if v.depth_conf is not None:
            observed=(v.depth_conf>.65)&old_mask&m&(o['depth']>0)&(state['depth']>0)
            depth_support=observed&(abs(o['depth_residual'])>.12)
            depth_footprint[observed]=abs(np.log(state['depth'][observed]/o['depth'][observed]))/v.depth_norm>.10
        footprint=dm|de|depth_footprint
        support=cv2.dilate((residual_mask|residual_edge|depth_support).astype('uint8'),np.ones((5,5),np.uint8)).astype(bool)
        if face_id is not None:
            local=cv2.dilate((o['lab']==face_id).astype('uint8'),np.ones((7,7),np.uint8)).astype(bool)
            support&=local
        overlap=float((footprint&support).sum()/max(footprint.sum(),1))
        improvement=float(frame.scores[i]-score)
        if footprint.sum()>=3 and overlap>=.5 and improvement>.0005:groups.add(o['group'])
        per.append(dict(view=i,group=o['group'],overlap=overlap,improvement=improvement))
    return len(groups)>=2,dict(changed_volume_fraction=fraction,supported_groups=sorted(groups),views=per)

def propose_edit(frame,model,q,R,route,provider=None):
    """Opt-in caller supplies provider or uses the configured correction API.
    Only fitting residual overlays are sent; exactly one structured proposal.
    """
    if not route.get('eligible') or model.source is None:raise ValueError('structure route not authorized')
    shape=model.build(q);code=model.code(q);bb=shape.BoundingBox()
    legal=[int(x['face']) for x in route['localized_faces'][:6]]
    from analysis13 import intrinsic
    descriptions=[f for f in intrinsic(shape)['faces'] if f['id'] in legal]
    req=dict(task='Propose at most one localized geometric CSG correction to the current CAD. If evidence is ambiguous return {"op":"none"}. Use only source coordinates, never invent unseen features.',
             schema={'op':['none',*sorted(OPS)],'face_id':legal,'center':'XYZ in CAD units; cylinder center at axial midpoint',
                     'radius':'cylinder only','length':'cylinder only','axis':'unit XYZ; cylinder only','size':'XYZ box lengths, box only','reason':'short'},
             bbox=[[bb.xmin,bb.ymin,bb.zmin],[bb.xmax,bb.ymax,bb.zmax]],
             source_to_render_rotation=np.asarray(R).tolist(),projection_gauge='For orthographic, rotate source, then center bbox and normalize longest axis to one. Return edit in original SOURCE coordinates, not normalized image coordinates.',source=code[:24000],localized_evidence=route['localized_faces'][:6],localized_brep_faces=descriptions,continuous_rank=route.get('continuous_rank'),continuous_unexplained_fraction=route.get('continuous_unexplained_fraction'),views=[])
    images=[]
    # Keep the optional repair prompt bounded: at most four fit photographs
    # with their residual overlays. The deterministic judge still uses all
    # fitting observations (see localized_edit and direct12.refine).
    ranked=[]
    for i,(v,o) in enumerate(zip(frame.views,frame.observations)):
        local=np.isin(o['lab'],legal)
        residual=(o['mask']^o['observed'])|(o['observed_inner']&(dist(o['inner'])>2))
        if v.depth_conf is not None:residual|=(v.depth_conf>.65)&(abs(o['depth_residual'])>.12)
        zone=cv2.dilate(local.astype(np.uint8),np.ones((7,7),np.uint8))>0
        rank=float((zone&residual).sum()/max(1,zone.sum()))+.1*float(zone.mean())
        ranked.append((rank,i,o['group']))
    chosen=[];seen=set()
    for _,i,g in sorted(ranked,key=lambda a:(-a[0],a[1])):
        if g not in seen:chosen.append(i);seen.add(g)
        if len(chosen)>=4:break
    if len(chosen)<min(4,len(ranked)):
        chosen+= [i for _,i,_ in sorted(ranked,key=lambda a:(-a[0],a[1])) if i not in chosen][:4-len(chosen)]
    for i in sorted(chosen):
        v,o=frame.views[i],frame.observations[i]
        # Blue = missing occupancy, red = excess; green = observed edge mismatch.
        canvas=np.full((*v.mask.shape,3),245,np.uint8)
        canvas[o['observed']]=[180,180,180]
        canvas[o['mask']&~o['observed']]=[25,25,230] # BGR red
        canvas[o['observed']&~o['mask']]=[230,40,25] # BGR blue
        canvas[o['observed_inner']&(dist(o['inner'])>2)]=[25,210,25]
        if v.depth_conf is not None:canvas[(v.depth_conf>.65)&(abs(o['depth_residual'])>.12)]=[175,40,175]
        image=cv2.imread(str(v.v['image']))
        if image is not None:
            image=cv2.resize(image,(canvas.shape[1],canvas.shape[0]))
            images.append(cv2.imencode('.png',image)[1].tobytes())
        images.append(cv2.imencode('.png',canvas)[1].tobytes())
        req['views'].append(dict(index=i,projection=v.v.get('projection','pinhole'),front=v.v.get('front'),
                                 R=np.asarray(v.v.get('R',[])).tolist(),t=np.asarray(v.v.get('t',[])).tolist(),
                                 K=np.asarray(v.v.get('K',[])).tolist(),group=o['group']))
    if provider is None:
        from correction10 import request_json
        provider=lambda req,images:request_json(req,images,cap=4096)
    proposal=provider(req,images)
    if not isinstance(proposal,dict):raise ValueError('invalid proposal')
    if proposal.get('op')=='none':return None,{'status':'no_proposal'}
    face=proposal.get('face_id')
    if type(face) is not int or face not in legal:raise ValueError('proposal face outside evidence region')
    p=ParametricCAD(patch_source(code,shape,proposal))
    ok,evidence=localized_edit(frame,shape,p.initial,R,route,face_id=face)
    return (p if ok else None),dict(status='candidate_localized' if ok else 'candidate_rejected',evidence=evidence,proposal=proposal)
