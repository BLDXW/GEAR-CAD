"""One shared evidence system for GEAR pose, numerical authorization and editing.
A face index is local to a frozen linearization; never assume persistent
kernel face ordering after a Boolean or continuous parameter edit.
"""
from __future__ import annotations
import math, collections, numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from direct12 import View, mesh

def view_loss(view,tris,R):
    """The deterministic selection merit uses the same occupancy/edge channels
    as the finite-difference residual, plus the symmetric boundary safeguard.
    Scores are not VISTA J. Audit is evaluated on exactly this same merit.
    """
    state=view.evaluate(tris,R)
    return state['merit'],state['residual'],state['mask'],state['inner']

def scores(views,tris,R):
    return np.asarray([view_loss(v,tris,R)[0] for v in views])

def project_nuisance(J,N,r=None):
    if isinstance(N,BlockNuisance):return N.project(J,r)
    J=np.asarray(J,float)
    r=None if r is None else np.asarray(r,float).copy()
    rank=0
    if N is not None and np.asarray(N).size:
        A,s,_=np.linalg.svd(N,full_matrices=False)
        A=A[:,s>max(1e-8,s[0]*1e-5)] if len(s) else A[:,:0]
        rank=A.shape[1];J=J-A@(A.T@J)
        if r is not None:r=r-A@(A.T@r)
    return J,r,rank

def group_fraction(n,base=.025):
    """Preserve sparse-view authority; scale relative energy to dense groups."""
    return min(float(base),.5/max(1,int(n)))

class BlockNuisance:
    """Orthogonal projection onto per-view nuisance spaces and global modes.
    Local supports are disjoint; global columns are orthogonalized against
    local spaces first. Never materialize an N_pixels × (7*N_views) matrix.
    """
    def __init__(self,blocks,global_columns=None):
        self.local=[]
        def basis(A):
            U,s,_=np.linalg.svd(np.asarray(A,float),full_matrices=False)
            return U[:,s>max(1e-8,s[0]*1e-5)] if len(s) else U[:,:0]
        for sl,cols in blocks:
            if len(cols):self.local.append((sl,basis(np.column_stack(cols))))
        self.global_basis=None
        if global_columns:
            G=self._local(np.column_stack(global_columns))
            self.global_basis=basis(G)
        self.rank=sum(A.shape[1] for _,A in self.local)+(0 if self.global_basis is None else self.global_basis.shape[1])
    def _local(self,x):
        x=np.asarray(x,float).copy()
        for sl,A in self.local:x[sl]-=A@(A.T@x[sl])
        return x
    def project(self,J,r=None):
        J=self._local(J)
        r=None if r is None else self._local(r)
        if self.global_basis is not None:
            G=self.global_basis;J-=G@(G.T@J)
            if r is not None:r-=G@(G.T@r)
        return J,r,self.rank

def transition_evidence(views,groups,oldmesh,oldR,newmesh,newR,*,trusted=False):
    """Local, directional evidence in the existing renderer, not a new score.
    A view with no changed projected support is neutral, not a negative vote.
    Edge votes require observed localized edge gain/loss; metric-depth votes
    require common valid high-confidence pixels and no disappearing support.
    """
    per=[]
    for v in views:
        a=v.evaluate(oldmesh,oldR);b=v.evaluate(newmesh,newR)
        ma,mb=a['mask'],b['mask'];ea,eb=a['inner'],b['inner'];obs=v.inner
        union=max(1,int((ma|mb).sum()))
        sil_change=float((ma^mb).sum()/union)
        sil_gain=float(a['silhouette_loss']-b['silhouette_loss'])
        ker=np.ones((5,5),np.uint8)
        dil=lambda x:cv2.dilate(x.astype('uint8'),ker)>0
        # Directed changed edge footprint; good = add observed or remove false
        # edge, bad = add unsupported or remove observed edge.
        add=eb&~dil(ea);remove=ea&~dil(eb);near=dil(obs)
        good=(add&near)|(remove&~near);bad=(add&~near)|(remove&near)
        n=int(good.sum()+bad.sum());ng=int(good.sum());nb=int(bad.sum())
        ys,xs=np.where(good);spread=len(set(zip((ys//8).tolist(),(xs//8).tolist())))
        edge_gain=float(a['interior_loss']-b['interior_loss'])
        edge_ok=bool(trusted and obs.sum()>=8 and n>=12 and ng/max(1,n)>=.7 and spread>=2 and edge_gain>.008)
        depth_ok=False;depth_gain=0.;depth_pixels=0;lost_depth=0
        if trusted and v.depth_reason=='metric' and v.depth_conf is not None:
            measured=(v.depth_conf>=.75)
            common=measured&ma&mb&(a['depth']>1e-8)&(b['depth']>1e-8)
            changed=common&(np.abs(a['depth_residual']-b['depth_residual'])>.05)
            depth_pixels=int(changed.sum());lost_depth=int((measured&ma&~mb).sum())
            if depth_pixels:
                depth_gain=float(np.mean(np.abs(a['depth_residual'][changed])-np.abs(b['depth_residual'][changed])))
                depth_ok=bool(depth_pixels>=12 and depth_gain>.025 and lost_depth<=max(2,.04*depth_pixels))
        envelope_ok=bool(sil_change>.015 and sil_gain>.009)
        motion=float(a['merit']-b['merit'])
        contradict=bool(motion<-.006 or (sil_change>.015 and sil_gain<-.012) or (depth_pixels>=12 and depth_gain<-.025))
        status='opposes' if contradict else 'supports' if (envelope_ok or edge_ok or depth_ok) and motion>0 else 'not_sensitive' if sil_change<.002 and n<4 and depth_pixels<4 else 'weak'
        per.append(dict(status=status,merit_gain=motion,silhouette_change=sil_change,silhouette_gain=sil_gain,interior_gain=edge_gain,edge_good=ng,edge_bad=nb,edge_spread=spread,edge_supported=edge_ok,metric_depth_supported=depth_ok,metric_depth_gain=depth_gain,metric_depth_pixels=depth_pixels,envelope_supported=envelope_ok,metric_depth_lost=lost_depth))
    def grouped(pred):return [i for i,g in enumerate(groups) if any(pred(per[j]) for j in g)]
    envelope=grouped(lambda x:x['envelope_supported'] and x['status']!='opposes')
    if all(v.v.get('projection')=='orthographic' for v in views):
        # Opposite rays can resolve different inner edges but share an outline.
        chosen=[]
        for k in envelope:
            if axis_count(views,[groups[i][0] for i in chosen+[k]])>len(chosen):chosen.append(k)
        envelope=chosen
    return dict(views=per,support_groups=grouped(lambda x:x['status']=='supports'),
                oppose_groups=grouped(lambda x:x['status']=='opposes'),
                envelope_groups=envelope,
                inner_groups=grouped(lambda x:x['edge_supported'] and x['status']!='opposes'),
                metric_groups=grouped(lambda x:x['metric_depth_supported'] and x['status']!='opposes'))

def pose_change_authorized(info,angle,*,ambiguous=False):
    if info['oppose_groups']:return False,'contradictory_views'
    if angle<=8:return True,'small_continuous_pose'
    # For large rotations, the silhouette must actually distinguish the pose,
    # or independently supported local interior/depth changes must do so.
    if len(info['envelope_groups'])>=2:return True,'multi_view_envelope'
    if len(info['metric_groups'])>=2:return True,'multi_view_metric_depth'
    if len(info['inner_groups'])>=2 and not ambiguous:return True,'multi_view_local_edges'
    return False,'large_pose_not_independently_distinguished'

def profile_identifiability(table,min_margin=.0015):
    """Finite profiled-cost diagnostic, NOT a calibrated likelihood CI.
    A separated interior minimum is distinct from monotone or flat evidence.
    """
    good=sorted([x for x in table if x.get('cost') is not None],key=lambda x:x['offset'])
    if len(good)<3:return dict(status='insufficient_samples',best=None,margin=0.)
    i=min(range(len(good)),key=lambda k:(good[k]['cost'],abs(good[k]['offset'])))
    b=good[i];base=min(good,key=lambda x:abs(x['offset']))
    gain=float(base['cost']-b['cost'])
    if gain<min_margin or abs(b['offset'])<1e-9:
        return dict(status='flat_or_no_gain',best=float(b['offset']),margin=max(0.,gain))
    if i==0 or i==len(good)-1:return dict(status='direction_only',best=float(b['offset']),margin=gain)
    # Both sides must rise; separated competing minima count as ambiguous.
    left=min(x['cost'] for x in good[:i]);right=min(x['cost'] for x in good[i+1:])
    margin=float(min(left,right)-b['cost'])
    return dict(status='bounded_minimum' if margin>=min_margin else 'ambiguous_minimum',best=float(b['offset']),margin=margin,gain=gain)

def protected_feature_conflicts(frame,candidate,R,*,old_density=.012,min_increase=.025):
    """Compare fixed original visible pixel regions, not unstable new face IDs.
    Protect strongly explained original evidence if it becomes contradictory
    in at least two independent fitting views. This is a proxy safeguard,
    not a proof of ground-truth geometric non-regression.
    """
    per=collections.defaultdict(dict)
    for v,o in zip(frame.views,frame.observations):
        g=o['group'];a=o['residual'];b=v.evaluate(candidate,R)['residual'];ids=o['ids'];n=v.mask.size
        for f in np.unique(ids[ids>=0]):
            f=int(f);m=ids==f;count=int(m.sum())
            if count<24 or len(frame.visible.get(f,()))<2:continue
            ix=np.tile(m.ravel(),3)
            old=float(a[ix]@a[ix])*n/count;new=float(b[ix]@b[ix])*n/count
            if old<=old_density and new-old>=min_increase and new>=2*max(old,1e-5):
                per[f][g]=dict(group=g,old_density=old,new_density=new,pixels=count)
    return [dict(face=f,groups=list(groups.values())) for f,groups in sorted(per.items()) if len(groups)>=2]

class EvidenceFrame:
    def __init__(self,shape,views,weights,groups,R,*,triangles=None,tracks=None):
        self.views=views;self.groups=groups;self.weights=np.asarray(weights,float);self.R=np.asarray(R,float)
        self.tris=mesh(shape) if triangles is None else triangles
        self.tracks=tracks or {}
        self.face_count=len(shape.Faces());labels_rows=[];self.raw=[];self.row_group=[];self.slices=[];self.observations=[];self.scores=[]
        self.visible=collections.defaultdict(set);self.errors=collections.defaultdict(lambda:collections.defaultdict(float))
        self.error_faces=collections.defaultdict(set);self.shape=shape
        group_ids={j:i for i,g in enumerate(groups) for j in g}
        cursor=0
        for j,(v,w) in enumerate(zip(views,self.weights)):
            state=v.evaluate(self.tris,R);loss,r,m,inner=state['merit'],state['residual'],state['mask'],state['inner'];self.scores.append(loss)
            group=group_ids[j]
            ids=state['ids']
            if ids is None:ids=np.full(v.mask.shape,-1,int)
            valid=ids>=0;distance,nearest=distance_transform_edt(~valid,return_indices=True)
            near=ids[tuple(np.clip(nearest[a],0,ids.shape[a]-1) for a in range(2))] if valid.any() else np.full_like(ids,-1)
            # Face attribution first on visible surface, then nearest visible
            # evidence within a bounded image-space radius. Beyond this stays
            # unassigned and cannot justify a particular feature edit.
            lab=np.where(valid,ids,np.where(distance<=max(3,.06*min(ids.shape)),near,-1))
            labels=np.tile(lab.ravel(),3);labels_rows.append(labels)
            self.raw.append(r*math.sqrt(w));self.row_group.append(np.full(len(r),group,int));self.slices.append(slice(cursor,cursor+len(r)));cursor+=len(r)
            # Track observed *residual* energy, not just visible face count.
            rr=r*r
            for face in np.unique(ids[valid]):
                f=int(face)
                if int((ids==f).sum())>=4:self.visible[f].add(group)
            total=max(float(rr.sum()),1e-12)
            for face in np.unique(labels[labels>=0]):
                f=int(face);energy=float(rr[labels==f].sum());self.errors[f][group]+=energy
                if energy>=max(.00008,.04*total) and f in self.visible and group in self.visible[f]:
                    self.error_faces[f].add(group)
            self.observations.append(dict(ids=ids,lab=lab,mask=m,inner=inner,observed=v.mask,observed_inner=v.inner,residual=r,depth=state['depth'],depth_residual=state['depth_residual'],group=group))
        self.raw=np.concatenate(self.raw);self.face_ids=np.concatenate(labels_rows);self.row_group=np.concatenate(self.row_group)
        # Frozen IRLS scale per row. A visible region supported by distinct
        # views receives more weight; weak/unassigned silhouette evidence
        # remains available for envelope correction, not local causation.
        scales=[]
        for j,v in enumerate(views):
            sl=self.slices[j];labels=self.face_ids[sl];r=self.raw[sl]
            support=np.ones(len(r))*.50
            for f in np.unique(labels[labels>=0]):
                k=len(self.visible.get(int(f),()))
                track=self.tracks.get(int(f),{});history=track.get('history_groups',0) if track.get('stable') else 0
                support[labels==f]=min(1.0,.65+.15*k+(.05 if k>=2 and history>=2 else 0.))
            # Original dimensionless per-pixel residual, not its normalization.
            amp=abs(r)*math.sqrt(v.mask.size/max(self.weights[j],1e-12))
            huber=np.minimum(1.,.65/np.maximum(amp,1e-9))
            scales.append(np.sqrt(support*huber))
        # Opposite orthographic silhouettes are the same measurement.
        # Preserve directed interior evidence. Normalize by total axis mass.
        self.axes=None
        if views and all(v.v.get('projection')=='orthographic' for v in views):
            self.axes=axis_groups(views)
            mass=np.zeros(len(views))
            for g in self.axes:
                n=len({group_ids[j] for j in g})
                mass[g]=self.weights[g]/n
            mass/=mass.sum()
            for j,v in enumerate(views):
                scales[j][:v.mask.size]*=math.sqrt(mass[j]/self.weights[j])
        self.scale=np.concatenate(scales)
        self.residual=self.raw*self.scale
        self.scores=np.asarray(self.scores)
    def vector(self,tris,R):
        return np.concatenate([v.residual(tris,R)*math.sqrt(w) for v,w in zip(self.views,self.weights)])*self.scale
    def zoom_column(self,tris,R,h=.025):
        # Global log half-width stress direction. No physical scale recovered.
        def sample(sign):
            return np.concatenate([v.residual(tris,R,dict(v.v,
                parallel_scale=v.v.get('parallel_scale',.55)*math.exp(sign*h)))*math.sqrt(w)
                for v,w in zip(self.views,self.weights)])*self.scale
        return (sample(1)-sample(-1))/(2*h)
    def relative_depth_blocks(self):
        # One unknown per-view log-depth gauge for estimated depth.
        for j,v in enumerate(self.views):
            if v.depth_obs is None or v.depth_reason!='estimated_relative':continue
            good=(v.depth_conf>0)&self.observations[j]['mask']
            if good.sum()<32:continue
            sl=self.slices[j];n=v.mask.size;col=np.zeros(3*n)
            root=np.sqrt(v.depth_conf);scaled=np.divide(self.observations[j]['depth_residual'],root,out=np.zeros_like(root),where=root>0)
            gain=np.maximum(0.,1-scaled**2)
            col[2*n:]=(v.depth_weight*root*good*gain/v.depth_norm).ravel()*math.sqrt(self.weights[j]/n)
            yield j,self.scale[sl]*col
    def relative_depth_nuisance(self):
        # Backward-compatible small-view diagnostic; native solver uses blocks.
        cols=[]
        for j,part in self.relative_depth_blocks():
            col=np.zeros(len(self.raw));col[self.slices[j]]=part;cols.append(col)
        return cols
    def weight_nuisance(self,col):
        return np.asarray(col,float)*self.scale
    def parameter_attribution(self,column):
        d=np.asarray(column,float);contrib=self.residual*d
        # Per-face derivative energy and residual alignment; unassigned rows
        # are reported but cannot establish a local semantic feature.
        total=max(float(d@d),1e-14);out=[]
        bins=self.face_ids+1
        energies=np.bincount(bins,weights=d*d)
        alignments=np.bincount(bins,weights=contrib)
        for k in np.flatnonzero(energies/total>=.025):
            f=int(k)-1;track=self.tracks.get(f,{})
            out.append(dict(face=f,track_id=track.get('id'),track_confident=track.get('stable',False),track_history_groups=track.get('history_groups',0),influence=float(energies[k]/total),misfit_alignment=float(alignments[k]),
                            visible_groups=len(self.visible.get(f,())),residual_groups=len(self.error_faces.get(f,()))))
        out.sort(key=lambda x:-abs(x['misfit_alignment']))
        group_energy=(np.bincount(self.row_group,weights=d*d,minlength=len(self.groups))/total).tolist()
        # Only attribution to real visible faces can favor local refinement.
        local=sum(abs(e['misfit_alignment']) for e in out if e['face']>=0 and e['visible_groups']>=2)
        local_any=sum(abs(e['misfit_alignment']) for e in out if e['face']>=0 and e['visible_groups']>=1)
        visible_groups=sorted(set().union(*(self.visible.get(e['face'],set()) for e in out if e['face']>=0 and e['influence']>=.08)))
        support=[('responsive' if x>=group_fraction(len(self.groups)) else 'weak_visible' if k in visible_groups else 'not_visible_or_unassigned') for k,x in enumerate(group_energy)]
        return dict(faces=out[:8],group_energy=group_energy,group_visibility=support,local_evidence=float(local),local_evidence_any=float(local_any),total_gradient=float(contrib.sum()))
    def authorize(self,J,N,tol=.015,min_group_fraction=.025,*,allow_single_depth=False):
        """Jointly project shape residual AND shape Jacobian off nuisance.
        SVD modes need independent viewing-group support, not just a large
        total singular value. Weak modes are explicitly reported, not edited.
        """
        J,r,nuisance_rank=project_nuisance(J,N,self.residual)
        min_group_fraction=group_fraction(len(self.groups),min_group_fraction)
        U,s,V=np.linalg.svd(J,full_matrices=False)
        modes=[];keep=[]
        for k,val in enumerate(s):
            energy=np.bincount(self.row_group,weights=U[:,k]**2,minlength=len(self.groups)).tolist()
            group_support=sum(x>=min_group_fraction for x in energy)
            if getattr(self,'axes',None):
                # Two directed groups on one axis cannot license a mask-only edit.
                axis_energy=[]
                edges=[]
                for j,v in enumerate(self.views):
                    sl=self.slices[j];a=U[sl,k];n=v.mask.size
                    axis_energy.append(float(a[:n]@a[:n]))
                    edges.append(float(a[n:]@a[n:]))
                axes=sum(sum(axis_energy[j]+edges[j] for j in g)>=min_group_fraction for g in self.axes)
                edge_groups=sum(sum(edges[j] for j in g)>=min_group_fraction for g in self.groups)
                group_support=min(group_support,max(axes,edge_groups))
            depth_groups=[];depth_support_pixels=0
            # A single perspective view may constrain a local parameter if
            # independent metric depth (not VGGT confidence) is responsive
            # over a spatially substantial measured surface region.
            if allow_single_depth and group_support==1:
                for j,v in enumerate(self.views):
                    if v.depth_reason!='metric' or v.depth_conf is None:continue
                    sl=self.slices[j];n=v.mask.size;z=U[sl.start+2*n:sl.stop,k].reshape(v.mask.shape)
                    m=(v.depth_conf>=.75)&self.observations[j]['mask']&(abs(z)>=.05*float(np.max(abs(z))))
                    zenergy=float(np.sum(z[m]**2));group=self.observations[j]['group']
                    if m.sum()>=12 and zenergy>=.45*max(energy[group],1e-12) and zenergy>=.10:
                        depth_groups.append(group);depth_support_pixels+=int(m.sum())
            one_depth=bool(group_support==1 and depth_groups)
            authorized=bool(val>max(tol,float(s[0])*.015) and (group_support>=2 or one_depth))
            modes.append(dict(singular=float(val),groups=group_support,authorized=authorized,authority='metric_depth_single' if authorized and one_depth else 'multi_view' if authorized else 'insufficient',group_energy=energy,metric_depth_groups=sorted(set(depth_groups)),metric_depth_support_pixels=depth_support_pixels,direction=V[k].tolist()))
            keep.append(authorized)
        keep=np.asarray(keep,bool)
        # The decomposition is useful even if no mode is authorized.
        proj=U[:,keep].T@r;explain=float(proj@proj);remaining=float(max(0.,r@r-explain));energy=float(r@r)
        report=dict(nuisance_rank=nuisance_rank,min_group_fraction=min_group_fraction,projected_residual_energy=energy,projected_fraction=energy/max(float(self.residual@self.residual),1e-12),explained_energy=explain,
                    unexplained_energy=remaining,unexplained_fraction=remaining/max(energy,1e-12),
                    modes=modes,rank=int(keep.sum()))
        return J,U[:,keep],s[keep],V[keep],r,report
    def localization(self):
        rows=[]
        for f,groups in self.error_faces.items():
            if len(groups)<2:continue
            energy=sum(self.errors[f].values())
            rows.append(dict(face=f,track_id=self.tracks.get(f,{}).get('id'),track_confident=self.tracks.get(f,{}).get('stable',False),groups=sorted(groups),energy=float(energy),visible_groups=sorted(self.visible[f])))
        rows.sort(key=lambda x:-x['energy'])
        assigned=float(self.raw[self.face_ids>=0]@self.raw[self.face_ids>=0]);total=float(self.raw@self.raw)
        return dict(localized_faces=rows,assigned_fraction=assigned/max(total,1e-12),raw_energy=total,
                    unexplained_unassigned=float(max(0,total-assigned)))
    def route(self,*,trusted,commit_authorized,numeric_info,pose_ambiguous=False,min_score=.035,convergence=None,profile_info=()):
        loc=self.localization();strong_groups=sum(any(self.scores[j]>min_score for j in g) for g in self.groups)
        reason='no_supported_structural_residual'
        eligible=False
        last=numeric_info[-1] if numeric_info else {}
        # With estimated perspective poses, a local structural proposal is
        # allowed only if the same residual survives removal of uncertain
        # camera modes, with independent evidence in at least three groups.
        camera_supported=trusted or (last.get('nuisance_rank',0)>0 and last.get('projected_fraction',0)>.70 and strong_groups>=3)
        # A local parameter already in the source may be unobservable rather
        # than missing topology. Require a link to one of the residual faces.
        local_ids={f['face'] for f in loc['localized_faces']}
        blocked=set()
        for name,a in last.get('parameter_attribution',{}).items():
            if sum(x>=group_fraction(len(self.groups)) for x in a.get('group_energy',[]))<2 and a.get('local_evidence_any',0)>1e-6 and any(f.get('face') in local_ids and f.get('influence',0)>.10 for f in a.get('faces',[])):
                blocked.add(name)
        unresolved={p['field'] for e in profile_info for p in e.get('trials',[]) if not p.get('authorized') and p.get('status') in ('ambiguous_minimum','flat_or_no_gain','insufficient_samples')}
        if pose_ambiguous or not camera_supported:reason='pose_or_camera_uncertainty'
        elif not commit_authorized:reason='no_independent_audit'
        elif strong_groups<2 or not loc['localized_faces']:reason='insufficient_independent_local_evidence'
        elif not numeric_info or not any(x.get('rank',0)>0 for x in numeric_info):reason='needs_parameterization_or_observability_review'
        elif convergence=='budget_exhausted':reason='continuous_budget_exhausted'
        elif blocked and (blocked & unresolved or not profile_info):reason='local_parameter_not_identifiable'
        elif numeric_info[-1].get('accepted'):reason='numeric_update_still_progressing'
        elif numeric_info[-1].get('unexplained_fraction',0)<.35:reason='continuous_model_can_explain_residual'
        elif loc['assigned_fraction']<.45:reason='residual_not_localized_to_admitted_geometry'
        else:reason='localized_residual_outside_observable_continuous_space';eligible=True
        if not last.get('accepted',False):
            for face in loc['localized_faces']:
                linked=[]
                for name,attr in last.get('parameter_attribution',{}).items():
                    for x in attr.get('faces',[]):
                        if x['face']==face['face']:
                            linked.append(dict(parameter=name,influence=x['influence'],alignment=x['misfit_alignment'],
                                source_operations=attr.get('source_operations',[])))
                linked.sort(key=lambda x:-abs(x['alignment']));face['continuous_parameter_links']=linked[:8]
        return dict(eligible=eligible,reason=reason,strong_groups=strong_groups,camera_supported=camera_supported,
                    continuous_rank=last.get('rank',0),continuous_unexplained_fraction=last.get('unexplained_fraction'),unidentifiable_local_parameters=sorted(blocked),profile_unresolved_parameters=sorted(unresolved),continuous_convergence=convergence,**loc)

def robust_channels(view,state):
    """Unexplained pixels outside a one-pixel segmentation/edge band."""
    def unmatched(a,b):
        near=cv2.dilate(b.astype('uint8'),np.ones((3,3),np.uint8))>0
        return int((a&~near).sum())
    m,o=state['mask'],view.mask
    far=(unmatched(m,o)+unmatched(o,m))/max(1,int((m|o).sum()))
    a,b=state['inner'],view.inner
    inner=(unmatched(a,b)+unmatched(b,a))/max(1,int(a.sum()+b.sum())) if b.sum()>=8 else 0.
    return far,inner,float((m^o).sum()/max(1,(m|o).sum())-far)


def axis_groups(views):
    from view_geometry import basis
    groups=[]
    directions=[basis(v.v['front'])[2] for v in views]
    for j,d in enumerate(directions):
        for g in groups:
            if abs(d@directions[g[0]])>math.cos(math.radians(5)):
                g.append(j)
                break
        else:groups.append([j])
    return groups

def axis_count(views,indices):
    """An orthographic silhouette cannot distinguish opposite viewing rays."""
    from view_geometry import basis
    axes=[]
    for j in indices:
        v=views[j].v
        d=basis(v['front'])[2] if 'front' in v else np.asarray(v['R'],float)[2]
        if not any(abs(d@a)>math.cos(math.radians(5)) for a in axes):axes.append(d)
    return len(axes)


def band_evidence(views,oldmesh,oldR,newmesh,newR):
    # Positive = improvement. Keep mask and inner edge separate.
    gains=[]
    for v in views:
        a=robust_channels(v,v.evaluate(oldmesh,oldR))
        b=robust_channels(v,v.evaluate(newmesh,newR))
        gains.append(np.subtract(a,b))
    g=np.asarray(gains)
    return dict(mask=float(g[:,0].mean()),edge=float(g[:,1].mean()),
                band=float(g[:,2].mean()),worst_mask=float(g[:,0].min()),
                axes=axis_count(views,np.flatnonzero(g[:,0]>.002)),
                per_view=g.tolist())


def feature_change(view,old,new,curved):
    """Signed changes on visible pixels only. A depth jump is not a crease."""
    from scipy.ndimage import binary_fill_holes
    def dil(x):
        return cv2.dilate(x.astype('uint8'),np.ones((3,3),np.uint8))>0
    def far(x,y):
        return int((x&~dil(y)).sum()+(y&~dil(x)).sum())
    a,b,o=old['mask'],new['mask'],view.mask
    area=max(1,int((a|b|o).sum()))
    def channels(m):
        outer=binary_fill_holes(m)
        return outer,outer&~m
    outer,hole=[(far(x,z)-far(y,z))/area for x,y,z in zip(channels(a),channels(b),channels(o))]
    # Use actual movement of the visible feature as a finite secant. Count
    # matching additions and removals in the changed footprint, not all edges.
    def occlusion(s):
        d=s['depth'];m=s['mask'];jump=np.zeros_like(m)
        for axis in (0,1):
            x=np.diff(d,axis=axis)
            cut=(abs(x)>10*view.v.get('parallel_scale',.55)/max(m.shape))
            cut&=np.take(m,range(1,m.shape[axis]),axis=axis)&np.take(m,range(m.shape[axis]-1),axis=axis)
            lo=[slice(None)]*2;hi=lo.copy()
            lo[axis]=slice(1,None);hi[axis]=slice(None,-1)
            jump[tuple(lo)]|=cut;jump[tuple(hi)]|=cut
        return dil(jump)
    occ=occlusion(old)|occlusion(new)
    wall=np.isin(new['ids'],curved) if new['ids'] is not None else np.zeros_like(b)
    ea,eb=old['inner'],new['inner']
    near=dil(view.inner)
    add=eb&~dil(ea);remove=ea&~dil(eb)
    good=(add&near)|(remove&~near)
    bad=(add&~near)|(remove&near)
    def vote(region):
        return [int((region&good).sum()),int((region&bad).sum())]
    wall=dil(wall)&~occ
    local=vote(~occ&~wall);curves=vote(wall)
    yes,no=np.add(local,curves).tolist()
    confidence=float(view.v.get('confidence',1))
    # Conservative margin, not a statistical independence assumption.
    margin=(yes-no)*confidence-2*math.sqrt(yes+no)
    resolved=robust_channels(view,old)[1]-robust_channels(view,new)[1]
    edge_ok=bool(view.inner.sum()>=8 and yes+no>=12 and margin>0 and resolved>0)
    raw=(int((a^o).sum())-int((b^o).sum()))/area
    return dict(outer=outer,aperture=hole,raw=raw,edge=resolved,
        local=local,curved_wall=curves,occlusion=vote(occ),margin=margin,
        responsive_pixels=yes+no,edge_supported=edge_ok,confidence=confidence,
        mask_before=far(a,o)/area,mask_after=far(b,o)/area,
        visible_change=int((a^b).sum())/area)

def band_guard(fit,audit,oldmesh,newmesh,R,*,shape=None,ambiguous=False):
    f=band_evidence(fit,oldmesh,np.eye(3),newmesh,R)
    a=band_evidence(audit,oldmesh,np.eye(3),newmesh,R)
    curved=[] if shape is None else [i for i,x in enumerate(shape.Faces())
                                      if x.geomType() in ('CYLINDER','CONE','TORUS')]
    reasons=[]
    stress=[];features={}
    for label,vs in (('fit',fit),('audit',audit)):
        delta=[];changes=[]
        for v in vs:
            high=View(v.v,maxsize=256,cache_size=0) if v.original_size>128 else v
            old=high.evaluate(oldmesh,np.eye(3));new=high.evaluate(newmesh,R)
            changes.append(feature_change(high,old,new,curved))
            if v.original_size<=128:continue
            target=cv2.erode(high.mask.astype('uint8'),np.ones((3,3),np.uint8))>0
            if target.sum()<.5*high.mask.sum():continue
            def mismatch(m):
                return float((m^target).sum()/max(1,int((m|target).sum())))
            delta.append(mismatch(old['mask'])-mismatch(new['mask']))
        if delta:stress.append(dict(split=label,gain=float(np.mean(delta)),worst=min(delta)))
        features[label]=changes
    # Audit can authorize local evidence only from axes unseen during fit.
    independent=[i for i,v in enumerate(audit) if axis_count(fit+[v],range(len(fit)+1))>
                 axis_count(fit,range(len(fit)))]
    def supports(vs,rows,ids):
        return axis_count(vs,[j for j in ids if rows[j]['edge_supported']])
    local_fit=supports(fit,features['fit'],range(len(fit)))
    local_audit=supports(audit,features['audit'],independent)
    combined=features['fit']+features['audit']
    # The observed boundary at source resolution must itself be preserved.
    # An erosion-only conflict cannot override corroborated internal edges.
    safe_boundary=all(min(x['outer'],x['aperture'])>=-.001 and x['raw']>=-.001
                      for x in combined)
    local_certificate=bool(local_fit>=2 and local_audit>=1 and safe_boundary and not ambiguous)
    large=bool(np.trace(R)<1+2*math.cos(math.radians(8)))
    if large:
        # A global frame change needs to explain more resolved error than
        # it leaves unexplained, separately on independent audit and fit.
        for label,rows in features.items():
            visible=[x for j,x in enumerate(rows) if label=='fit' or j in independent]
            if not visible or sum(x['mask_before']-2*x['mask_after'] for x in visible)<=0:
                reasons.append('unresolved_pose_'+label)
        if ambiguous:reasons.append('pose_ambiguity')
    for label,low,threshold in [('fit',f,.012),('audit',a,.004)]:
        for x,y in zip(features[label],low['per_view']):
            if min(x['outer'],x['aperture']) < -threshold or (y[0]<-threshold and not local_certificate):
                reasons.append('resolved_contour_loss')
                break
    if min(a['edge'],f['edge'])<-.05 and max(a['mask'],f['mask'])<.015:
        reasons.append('interior_contradiction')
    if f['axes']<2 and f['edge']<.025 and a['mask']<.002 and a['edge']<.025 and not local_certificate:
        reasons.append('no_independent_resolved_gain')
    if any(x['gain']<-.004 for x in stress) and not local_certificate:
        reasons.append('boundary_uncertainty')
    return dict(allowed=not reasons,reasons=list(dict.fromkeys(reasons)),fit=f,audit=a,
                stroke_test=stress,features=features,local_fit_axes=local_fit,
                local_audit_axes=local_audit,local_certificate=local_certificate)


def rank_observations(information,candidates,*,ridge=.015,limit=1):
    """SightCAD adapter. Each candidate provides a whitened Jacobian on
    *the same ordered fields*, optional nuisance columns and visibility
    weights for each row. No observed pixels, CAD truth or audit scores.
    """
    H=np.asarray(information,float)
    if H.ndim!=2 or H.shape[0]!=H.shape[1] or not len(H) or not np.isfinite(H).all() or not np.allclose(H,H.T) or np.linalg.eigvalsh(H)[0]<-1e-9 or not ridge>0:
        raise ValueError('invalid information')
    H=H+ridge**2*np.eye(len(H))
    pending={}
    for c in candidates:
        if c.get('split')=='audit':raise ValueError('reserved view')
        if c.get('feasible',True) is not True:continue
        key=str(c['id'])
        J=np.asarray(c['jacobian'],float);cost=float(c.get('cost',1))
        if key in pending or J.ndim!=2 or J.shape[1]!=len(H) or not np.isfinite(J).all() or not np.isfinite(cost) or cost<=0:raise ValueError('invalid candidate')
        w=np.asarray(c.get('visibility',np.ones(len(J))),float)
        if w.shape!=(len(J),) or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('invalid visibility')
        A=np.sqrt(w)[:,None]
        N=np.asarray(c.get('nuisance',np.empty((len(J),0))),float)
        if N.ndim!=2 or N.shape[0]!=len(J) or not np.isfinite(N).all():raise ValueError('invalid nuisance')
        B,_,_=project_nuisance(A*J,A*N)
        pending[key]=(B.T@B,cost)
    picked=[]
    for _ in range(min(limit,len(pending))):
        logdet=np.linalg.slogdet(H)[1]
        merit,key=max(((np.linalg.slogdet(H+B)[1]-logdet)/cost,k) for k,(B,cost) in pending.items())
        if merit<1e-8:break
        H=H+pending.pop(key)[0]
        picked.append(dict(id=key,gain_per_cost=float(merit),weakest=float(np.linalg.eigvalsh(H)[0])))
    return picked


def recommend_orthographic(model,information,candidates,*,limit=1,size=64,h=.035):
    """Offline next-view design at a frozen fit linearization. Render hypothetical
    silhouette sensitivities, not held-out pixels. External planners own feasibility.
    """
    from direct12 import ortho,posed_triangles
    import hashlib
    if not 32<=size<=128 or not 0<h<=.1:raise ValueError('invalid probing scale')
    names=[a[0] for a in model.fields]
    if names!=information['host_fields'] or hashlib.sha256(model.source.encode()).hexdigest()!=information['source_sha256']:
        raise ValueError('different CAD parameterization')
    if information['frame']!='fit_linearization':raise ValueError('expected fit frame')
    R=np.asarray(information['rotation']);q=np.asarray(information['at_parameters'])
    active=[names.index(k) for k in information['fields']]
    if len(active)>24 or not active:raise ValueError('invalid active block')
    eligible=[]
    for c in candidates:
        if c.get('split')=='audit' or any(k in c for k in ('image','mask','depth_npz')):raise ValueError('expected hypothetical cameras only')
        if c.get('feasible') is not True:continue
        d=np.asarray(c['front'],float)
        if d.shape!=(3,) or not np.isfinite(d).all() or np.linalg.norm(d)<1e-8:raise ValueError('invalid direction')
        eligible.append(c)
    if not eligible:return []
    probes=[]
    for j in active:
        d=np.zeros_like(q,dtype=float);d[j]=h
        probes.append([posed_triangles(mesh(model.build(q+sign*d)),R,True) for sign in (1,-1)])
    designs=[]
    for c in eligible:
        view=dict(size=(size,size),front=c['front'],parallel_scale=c.get('parallel_scale',.55))
        def mask(t):
            return cv2.GaussianBlur((ortho(t,view)>0).astype(np.float32),(5,5),1.).ravel()/size
        jac=np.column_stack([(mask(plus)-mask(minus))/(2*h) for plus,minus in probes])
        designs.append(dict(id=c['id'],jacobian=jac,cost=c.get('cost',1.),
                            visibility=c.get('visibility',np.ones(size*size))))
    return rank_observations(information['matrix'],designs,ridge=information['ridge'],limit=limit)
