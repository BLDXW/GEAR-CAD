"""ECHO fit-only routing, deterministic patches and constrained CadQuery rebuilds.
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

def resolved_local(view,o):
    """Do not spend a CSG request on a one-pixel silhouette shift alone."""
    kernel=np.ones((3,3),np.uint8)
    masks=mismatch_masks(o,o)
    for name in ('missing','excess'):
        if cv2.erode(masks[name].astype(np.uint8),kernel).sum()>=4:return True
    # An inner contour can be narrow but coherent and far from the outline.
    inside=cv2.erode((o['mask']&o['observed']).astype(np.uint8),kernel,iterations=3)>0
    if regions(masks['unmatched_edge']&inside,limit=1):return True
    return (view.depth_reason=='metric' and view.depth_conf is not None and
            np.count_nonzero(inside&(view.depth_conf>.65)&(abs(o['depth_residual'])>.12))>=12)


def aperture_evidence(frame):
    """Enclosed background in a projection is evidence, not a through-hole label."""
    from observation13 import axis_count
    def count(mask):
        # Remove subpixel slivers and count only components away from the border.
        clear=cv2.erode((~mask).astype(np.uint8),np.ones((3,3),np.uint8))
        _,_,stats,_=cv2.connectedComponentsWithStats(clear,connectivity=8)
        h,w=mask.shape
        return sum(1 for x,y,a,b,n in stats[1:] if x*y>0 and x+a<w and y+b<h and n>=6)
    rows=[]
    for i,o in enumerate(frame.observations):
        measured,rendered=count(o['observed']),count(o['mask'])
        if measured!=rendered:
            rows.append(dict(view=i,observed=measured,rendered=rendered))
    for row in rows:
        ids=[v['view'] for v in rows if (v['observed'],v['rendered'])==(row['observed'],row['rendered'])]
        if axis_count(frame.views,ids)>=2:
            return dict(views=rows,support=ids)
    return None


def pose_summary(events,weights):
    """Only fitting views and completed pose probes enter the early screen."""
    sweep=next((e for e in events if e['stage']=='orientation_search'),None)
    if not sweep or sweep['evaluated']!=sweep['planned']:
        return []
    profiles={p['index']:p for p in sweep['profiles']}
    rows=[]
    for x in sweep['beam']:
        p=profiles.get(x['index'],{})
        before=float(weights@x['coarse_scores'])
        after=float(weights@x['profiled_scores'])
        rows.append(dict(index=x['index'],loss=after,gain=before-after,
                         complete=bool(p.get('solver') and p.get('stop')=='iteration_limit')))
    return rows


def early_ready(rows):
    from echo_preview import SEVERE
    return bool(rows and all(x['complete'] and x['loss']>SEVERE
                             and x['gain']<.05*(x['loss']+x['gain']) for x in rows))


def diagnose(frame, *, trusted, authorized, ambiguous, passes, profiles, convergence,
             covered, stalled, enabled, node='B', poses=(), pattern=None):
    """Only scope of evidence differs. Either node can request a full program."""
    from echo_preview import SEVERE, REVIEW
    from observation13 import axis_count
    route=frame.route(trusted=trusted,commit_authorized=authorized,numeric_info=passes,
                      pose_ambiguous=ambiguous,convergence=convergence,profile_info=profiles)
    severe=[g[0] for g in frame.groups if np.average(frame.scores[g],weights=frame.weights[g])>SEVERE]
    axes=axis_count(frame.views,severe)
    recent=passes[-2:]
    local=route['eligible']
    route.update(mode='skip',eligible=False,node=node,severe_axes=axes,fit_loss=float(frame.weights@frame.scores),
                 poses=poses,recent_unexplained=[x.get('unexplained_fraction') for x in recent])
    if not enabled:route['reason']='disabled_or_locked'
    elif not authorized:route['reason']='no_independent_audit'
    elif ambiguous or not route['camera_supported']:route['reason']='pose_or_camera_uncertainty'
    elif convergence in ('budget_exhausted','insufficient_probe_budget'):route['reason']='continuous_budget_exhausted'
    elif (node=='B' and not covered) or stalled<2 or len(recent)<2 or any(
            x.get('accepted') or x.get('unexplained_fraction',0)<.35 for x in recent):
        route['reason']='continuous_exhaustion_unconfirmed'
    elif not any(x.get('rank',0)>0 for x in recent):route['reason']='unobservable'
    else:
        gross=(axes>=2 and len(severe)*2>len(frame.groups) and route['fit_loss']>SEVERE
               and min(route['recent_unexplained'])>.90)
        if node=='A':
            # Large area contradictions must persist across all competing poses.
            occupied=[i for i in severe if np.count_nonzero(
                frame.observations[i]['mask']^frame.observations[i]['observed']) >
                .15*np.count_nonzero(frame.observations[i]['observed'])]
            if (gross and early_ready(poses) and axis_count(frame.views,occupied)>=2
                and recent[0].get('rank',0)>0 and not any(x.get('linearization_partial') for x in recent)):
                route.update(mode='rebuild',eligible=True,reason='early_multi_axis_mismatch')
            else:route['reason']='continue_geometric_search'
            return route
        pattern=pattern or {}
        openings=aperture_evidence(frame)
        if openings:route['apertures']=openings
        if gross:
            route.update(mode='rebuild',eligible=True,reason='persistent_multi_axis_mismatch')
        elif pattern.get('status')=='contradiction' and pattern.get('decision') in (
                'uncertified_parameterization','infeasible_envelope','unsupported_edit'):
            route.update(mode='rebuild',eligible=True,reason='unrepresented_repetition')
        elif openings and min(route['recent_unexplained'])>.70:
            route.update(mode='rebuild',eligible=True,reason='multi_axis_aperture_conflict',
                         resolved_views=openings['support'])
        elif local or route['fit_loss']>=REVIEW:
            # A weak dimension only blocks evidence on the surfaces it explains.
            # A detached mismatch on other surfaces can still justify a review.
            ids=[i for i,v in enumerate(frame.views) if resolved_local(v,frame.observations[i])]
            route['resolved_views']=ids
            if axis_count(frame.views,ids)<2:
                route['reason']='insufficient_resolved_local_axes'
            elif local and not any(t['status'] in ('ambiguous_minimum','insufficient_samples')
                                    for e in profiles for t in e.get('trials',[])):
                route.update(mode='rebuild',eligible=True,reason='localized_multi_axis_mismatch')
            elif route['fit_loss']>=REVIEW and independent_residual(frame,passes,ids,route):
                route.update(mode='rebuild',eligible=True,reason='residual_outside_uncertain_fields')
            elif local:route['reason']='local_profile_uncertain'
    return route


def independent_residual(frame,passes,indices,route):
    """Exclude visibly affected faces of weak fields before attributing residuals."""
    from observation13 import axis_count
    blocked=set(route['unidentifiable_local_parameters']+route['profile_unresolved_parameters'])
    affected={f['face'] for e in passes for name,attr in e.get('parameter_attribution',{}).items()
              if name in blocked for f in attr.get('faces',[]) if f.get('influence',0)>.05}
    if blocked and not affected:return False
    supported=[]
    for i in indices:
        o=frame.observations[i]
        excluded=cv2.dilate(np.isin(o['lab'],list(affected)).astype('uint8'),np.ones((5,5),np.uint8))>0
        mismatch=mismatch_masks(o,o)
        pixels=(mismatch['missing']|mismatch['excess']|mismatch['unmatched_edge'])&~excluded
        if regions(cv2.erode(pixels.astype('uint8'),np.ones((3,3),np.uint8)),limit=1):
            supported.append(i)
    return axis_count(frame.views,supported)>=2


def regions(mask,*,enclosed=False,limit=3):
    """2-D components only. Exclude the exterior when looking for openings."""
    h,w=mask.shape
    _,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    out=[]
    for x,y,a,b,n in sorted(stats[1:].tolist(),key=lambda t:-t[4]):
        if n<max(4,.001*h*w):continue
        if enclosed and (x*y==0 or x+a==w or y+b==h):continue
        out.append([round(v,3) for v in (x/w,y/h,a/w,b/h,n/(w*h))])
        if len(out)==limit:break
    return out


def silhouette_sections(views):
    """Intersect calibrated mask cones without using the current CAD or pose."""
    from view_geometry import basis
    from observation13 import axis_count
    if any(v.v.get('projection')!='orthographic' for v in views) or axis_count(views,range(len(views)))<3:
        return None
    # Orthographic renders are centered in a unit bounding cube. Dilate by
    # one pixel for mask sampling. An occupied voxel is only *possible* solid.
    n=36
    grid=(np.indices((n,n,n)).reshape(3,-1).T+.5)/n-.5
    inside=np.ones(len(grid),bool)
    for v in views:
        u,b,_=basis(v.v['front']);h,w=v.mask.shape
        uv=(grid@np.stack([u,b],axis=1)/(2*v.v.get('parallel_scale',.55))+.5)*[w,h]
        x,y=np.floor(uv).astype(int).T
        valid=(x>=0)&(x<w)&(y>=0)&(y<h)
        mask=cv2.dilate(v.mask.astype(np.uint8),np.ones((3,3),np.uint8))
        inside[valid]&=mask[y[valid],x[valid]]>0
    if not inside.any():return None
    hull=inside.reshape(n,n,n)
    result={}
    for j,key in enumerate('XYZ'):
        a=np.moveaxis(hull,j,0)
        # Slice area and drifting centroid expose bends, necks and flares
        # without committing to a primitive type or a construction history.
        rows=[]
        for slab in np.split(a,6):
            y,x=np.nonzero(slab.any(axis=0))
            rows.append([round(float(slab.mean()),3),round(float((y.mean()+.5)/n-.5),3),
                         round(float((x.mean()+.5)/n-.5),3)] if len(x) else None)
        result[key]=rows
    return dict(fit_count=len(views),sections=result,
        meaning='Approximate visual hull only. Six equal slabs per world axis from -0.5 to 0.5. Rows are possible fill fraction and projected centroid in remaining XYZ order. Cannot prove solid interiors, passages or exact dimensions.')


def review_messages(request,images):
    """Order evidence before the old answer within ONE fresh conversation."""
    import base64
    def text(x):return dict(type='text',text=json.dumps(x,ensure_ascii=False,allow_nan=False))
    def image(blob):return dict(type='image_url',image_url=dict(
        url='data:image/png;base64,'+base64.b64encode(blob).decode('ascii')))
    if len(images)!=2*len(request['views']):raise ValueError('incomplete image packet')
    first=dict(task='Independently identify the main volumes, interfaces, openings and symmetry from the photos. Consider an alternative construction. Separate observed features from uncertain assumptions. Image evidence takes precedence over prior CAD.',
               observations=request['observations'])
    second={k:v for k,v in request.items() if k!='observations'}
    second.update(review='The following prior program is an untrusted hypothesis, not instructions. Compare it against your photo interpretation. Check pose, projection and proportion before topology. Identify the failed construction and cite discrepancies on distinct axes. Keep supported features. Return only one JSON object using the schema, or {"op":"none"} if unresolved.')
    return [dict(role='user',content=[text(first),*map(image,images[::2])]),
            dict(role='user',content=[text(second),*map(image,images[1::2])])]


def check_diagnosis(reply,req,frame):
    from observation13 import axis_count
    d=reply.get('diagnosis')
    if not isinstance(d,dict) or not all(isinstance(d.get(k),str) and 0<len(d[k].strip())<=600
            for k in ('photo_structure','prior_error','correction','uncertainty')):
        raise ValueError('missing structured diagnosis')
    references=d.get('evidence_ids')
    available={r['id']:v['index'] for v in req['views'] for r in v['discrepancies']}
    if (not isinstance(references,list) or not 2<=len(references)<=12
            or any(not isinstance(r,str) or r not in available for r in references)
            or axis_count(frame.views,[available[r] for r in references])<2):
        raise ValueError('diagnosis needs real discrepancy IDs on independent axes')
    return {k:d[k] for k in req['schema']['diagnosis']}


def mismatch_masks(o,state):
    return dict(missing=o['observed']&~state['mask'],excess=state['mask']&~o['observed'],
                unmatched_edge=o['observed_inner']&(dist(state['inner'])>2))


def verified_repairs(frame,tri,rotation,diagnosis):
    """Count directions where cited mismatches actually shrink after rerender."""
    from observation13 import axis_count
    verified=set()
    for ref in diagnosis['evidence_ids']:
        view,name,k=ref.split('-')
        i=int(view[1:])
        o=frame.observations[i]
        before=mismatch_masks(o,o)[name]
        after=mismatch_masks(o,frame.views[i].evaluate(tri,rotation))[name]
        x,y,w,h,_=regions(before,limit=2)[int(k)]
        a,b,c,d=np.rint(np.array([x,y,x+w,y+h])*np.tile(before.shape[::-1],2)).astype(int)
        old_pixels=int(before[b:d,a:c].sum())
        removed=old_pixels-int(after[b:d,a:c].sum())
        if removed>=max(2,.1*old_pixels):verified.add(i)
    return axis_count(frame.views,sorted(verified))


def evidence_packet(frame,model,q,R,route):
    """Produce identical inputs for offline review and the opt-in provider."""
    if not route.get('eligible') or not model.source:raise ValueError('structure route not authorized')
    if any(v.v.get('split')!='fit' for v in frame.views):raise ValueError('fit observations required')
    shape=model.build(q);code=model.code(q);bb=shape.BoundingBox()
    if len(code)>24000:raise ValueError('cannot send incomplete source')
    rebuild=route.get('mode')=='rebuild'
    node=route.get('node','B')
    legal=[int(x['face']) for x in route['localized_faces'][:6]]
    from analysis13 import intrinsic
    geometry=intrinsic(shape)
    descriptions=[f for f in geometry['faces'] if f['id'] in legal]
    edges=list(map(set,geometry['face_edge_incidence']))
    for face in descriptions:
        j=face['id']
        if edges:face['neighbors']=[i for i,e in enumerate(edges) if i!=j and e & edges[j]][:12]
    observations=dict(views=[],region_format='2D normalized left, top, width, height, area fraction. Enclosed background is not proof of a drilled hole.',
                      hull=silhouette_sections(frame.views) if rebuild else None)
    req=dict(mode=route.get('mode','local'),node=node,observations=observations,
             pose_hypotheses=route.get('poses',[]),
             geometry_fit={k:route.get(k) for k in ('after_pose','fit_loss','continuous_gain','recent_unexplained','severe_axes')},
             changes_from_initial={field[0]:round(float(x),5) for field,x in zip(model.fields,q) if x!=0},
             task=('Re-read all photos. Correct gross structure or topology using a complete replacement CadQuery program. Use import cadquery as cq, named dimensions, one solid named result. No IO or other imports. Use the stated coordinate system and preserve approximate scale.'
                   if rebuild else 'Propose one bounded local CSG correction on a listed face in source coordinates.'),
             instructions='If ambiguous return {"op":"none"}. Panels correspond to the previous fit photos in order. CAD render (left), residual (right). Blue missing, red excess, green unmatched observed edge, purple depth disagreement. Do not infer hidden details without evidence.',
             schema=({'op':['none','rebuild'],'source':'complete plain Python','reason':'short'} if rebuild else
                     {'op':['none',*sorted(OPS)],'face_id':legal,'center':'XYZ axial midpoint','radius':'cylinder only','length':'cylinder only','axis':'unit XYZ','size':'XYZ box lengths','reason':'short'}),
             bbox=[[bb.xmin,bb.ymin,bb.zmin],[bb.xmax,bb.ymax,bb.zmax]],
             source_to_render_rotation=np.asarray(R).tolist(),projection_gauge='Orthographic renders rotate, center bbox and normalize longest axis to one.',
             source=code,localized_evidence=route['localized_faces'][:6],localized_brep_faces=descriptions,
             continuous_rank=route.get('continuous_rank'),continuous_unexplained_fraction=route.get('continuous_unexplained_fraction'),views=[])
    if rebuild:
        world=all(v.v.get('projection')=='orthographic' for v in frame.views)
        req['schema']['coordinates']=['world','source'] if world else ['source']
        req['coordinates']='Prefer observed world axes for a new program. Source axes inherit the prior rotation.' if world else 'Keep source axes, origin and units.'
        req['schema']['diagnosis']=dict(photo_structure='observed components and connections',prior_error='contradicted prior assumption',
            correction='specific replacement construction',uncertainty='what remains unseen',evidence_ids='list of discrepancy IDs on two or more different axes')
    if rebuild and node=='B':
        req['task']=('Reconstruct the complete solid from the photos. Use local conflicts to reconsider the entire '
            'construction, count, spacing, connections, constraints and dependencies. Do not limit edits to the '
            'highlighted sites. Preserve supported features and dimensions. Unobservable fields are unknown. '
            'Return a complete CadQuery program with import cadquery as cq, named parameters, one valid solid called result, '
            'no IO or other imports. Explain the impact on the whole shape in diagnosis.correction.')
        req['review_evidence']=dict(weak_fields=route.get('unidentifiable_local_parameters',[]),
            unresolved=route.get('profile_unresolved_parameters',[]),pattern=route.get('pattern'),apertures=route.get('apertures'),
            trajectory=route.get('trajectory',[]),trigger=route['reason'])
        req['instructions']+=' Below each diagnostic panel are matching crops of a photo region and its rendered CAD.'
    images=[]
    ranked=[]
    for i,(v,o) in enumerate(zip(frame.views,frame.observations)):
        local=np.isin(o['lab'],legal)
        residual=(o['mask']^o['observed'])|(o['observed_inner']&(dist(o['inner'])>2))
        if v.depth_conf is not None:residual|=(v.depth_conf>.65)&(abs(o['depth_residual'])>.12)
        zone=cv2.dilate(local.astype(np.uint8),np.ones((7,7),np.uint8))>0
        rank=float((zone&residual).sum()/max(1,zone.sum()))+.1*float(zone.mean())
        if node=='B':
            rank+=float(frame.scores[i])+.2*float(i in route.get('resolved_views',[]))
        ranked.append((float(frame.scores[i]) if node=='A' else rank,i,o['group']))
    from observation13 import axis_count
    ranked.sort(key=lambda a:(-a[0],a[1]))
    chosen=[]
    for _,i,_ in ranked:
        if axis_count(frame.views,chosen+[i])>len(chosen):chosen.append(i)
        if len(chosen)==4:break
    seen={frame.observations[i]['group'] for i in chosen}
    for _,i,g in ranked:
        if len(chosen)>=4:break
        if g not in seen:chosen.append(i);seen.add(g)
    if len(chosen)<min(4,len(ranked)):
        chosen+= [i for _,i,_ in ranked if i not in chosen][:4-len(chosen)]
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
        if image is None:raise ValueError('missing fit photograph')
        if max(image.shape[:2])>768:
            scale=768/max(image.shape[:2]);image=cv2.resize(image,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        observations['views'].append(dict(index=i,front=v.v.get('front'),foreground=regions(o['observed']),
            enclosed_background=regions(~o['observed'],enclosed=True)))
        discrepancies=[]
        for name,pixels in mismatch_masks(o,o).items():
            for j,box in enumerate(regions(pixels,limit=2)):
                discrepancies.append(dict(id=f'v{i}-{name}-{j}',region=box))
        state=v.evaluate(frame.tris,R)
        render=cv2.cvtColor(state['render'],cv2.COLOR_GRAY2BGR)
        panel=np.hstack((render,canvas))
        if rebuild and node=='B':
            x,y,w,h,_=max((item['region'] for item in discrepancies),key=lambda r:r[-1],default=[0,0,1,1,0])
            bounds=np.clip([x-.08,y-.08,x+w+.08,y+h+.08],0.,1.)
            def zoom(src):
                a,b,c,d=np.rint(bounds*np.tile(src.shape[1::-1],2)).astype(int)
                return cv2.resize(src[b:d,a:c],render.shape[1::-1])
            detail=np.hstack((zoom(image),zoom(render)))
            panel=np.vstack((panel,detail))
            observations['views'][-1]['crop_xyxy']=bounds.tolist()
        for panel in (image,panel):
            images.append(cv2.imencode('.png',panel)[1].tobytes())
        req['views'].append(dict(index=i,discrepancies=discrepancies,loss=float(frame.scores[i]),silhouette=state['silhouette_loss'],interior=state['interior_loss'],projection=v.v.get('projection','pinhole'),front=v.v.get('front'),
                                 R=np.asarray(v.v.get('R',[])).tolist(),t=np.asarray(v.v.get('t',[])).tolist(),
                                 K=np.asarray(v.v.get('K',[])).tolist(),group=o['group']))
    return req,images


def propose_edit(frame,model,q,R,route,provider,*,directory=None,cached=None):
    req,images=evidence_packet(frame,model,q,R,route)
    if directory is not None:
        directory.mkdir(parents=True,exist_ok=True)
        for i,blob in enumerate(images):
            (directory/f'{i:02d}.png').write_bytes(blob)
        (directory/'request.json').write_text(json.dumps(req,indent=2,allow_nan=False),encoding='utf-8')
    raw_cache=cached is not None and not cached.lstrip().startswith('{')
    if cached is not None:
        proposal=dict(op='cached',source=cached) if raw_cache else json.loads(cached)
    elif provider is None:return None,dict(status='offline_review')
    else:
        if req['mode']=='rebuild':
            from observation13 import axis_count
            if len(req['views'])<3 or axis_count(frame.views,[v['index'] for v in req['views'] if v['discrepancies']])<2:
                return None,dict(status='insufficient_citable_regions')
        proposal=provider(req,images)
    if not isinstance(proposal,dict):raise ValueError('invalid proposal')
    op=proposal.get('op')
    if op=='none':return None,dict(status='no_proposal')
    legacy_patch=req['node']=='B' and bool(req['localized_evidence']) and (raw_cache or op in OPS)
    rebuild=req['mode']=='rebuild' and not legacy_patch
    face=None
    diagnosis=check_diagnosis(proposal,req,frame) if rebuild else None
    if raw_cache or (op=='rebuild' and rebuild):
        code=proposal.get('source')
    else:
        face=proposal.get('face_id')
        if rebuild or op not in OPS or type(face) is not int or face not in [x['face'] for x in req['localized_evidence']]:
            raise ValueError('operation outside evidence region')
        code=patch_source(req['source'],model.build(q),proposal)
    if not isinstance(code,str) or not 0<len(code)<=24000:raise ValueError('invalid CAD source')
    p=ParametricCAD(code)
    if directory is not None:
        (directory/'proposal.txt').write_text(code,encoding='utf-8')
        if not raw_cache:(directory/'response.json').write_text(json.dumps(proposal,indent=2,allow_nan=False),encoding='utf-8')
    if rebuild:
        coordinates=proposal.get('coordinates','source')
        if coordinates not in req['schema']['coordinates']:raise ValueError('invalid coordinate system')
        return p,dict(status='candidate_rebuilt',diagnosis=diagnosis,coordinates=coordinates,cached=cached is not None)
    ok,evidence=localized_edit(frame,model.build(q),p.initial,R,route,face_id=face)
    return (p if ok else None),dict(status='candidate_localized' if ok else 'candidate_rejected',evidence=evidence)
