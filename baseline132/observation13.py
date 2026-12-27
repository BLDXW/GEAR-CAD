"""One shared evidence system for GEAR pose, numerical authorization and editing.
A face index is local to a frozen linearization; never assume persistent
kernel face ordering after a Boolean or continuous parameter edit.
"""
from __future__ import annotations
import math, collections, numpy as np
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
    J=np.asarray(J,float)
    r=None if r is None else np.asarray(r,float).copy()
    rank=0
    if N is not None and np.asarray(N).size:
        A,s,_=np.linalg.svd(N,full_matrices=False)
        A=A[:,s>max(1e-8,s[0]*1e-5)] if len(s) else A[:,:0]
        rank=A.shape[1];J=J-A@(A.T@J)
        if r is not None:r=r-A@(A.T@r)
    return J,r,rank

class EvidenceFrame:
    def __init__(self,shape,views,weights,groups,R,*,triangles=None,tracks=None):
        self.views=views;self.groups=groups;self.weights=np.asarray(weights,float);self.R=np.asarray(R,float)
        self.tris=mesh(shape) if triangles is None else triangles
        self.faces=shape.Faces();self.tracks=tracks or {}
        self.face_count=len(self.faces);self.labels=[];self.raw=[];self.row_group=[];self.slices=[];self.observations=[];self.scores=[]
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
            labels=np.tile(lab.ravel(),3);self.labels.append(labels)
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
        self.raw=np.concatenate(self.raw);self.face_ids=np.concatenate(self.labels);self.row_group=np.concatenate(self.row_group)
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
        self.scale=np.concatenate(scales)
        self.residual=self.raw*self.scale
        self.scores=np.asarray(self.scores)
    def vector(self,tris,R):
        return np.concatenate([v.residual(tris,R)*math.sqrt(w) for v,w in zip(self.views,self.weights)])*self.scale
    def relative_depth_nuisance(self):
        # One unknown per-view log-depth gauge for estimated depth. Do not
        # project it out for independently metric depth.
        cols=[]
        for j,v in enumerate(self.views):
            if v.depth_obs is None or v.depth_reason!='estimated_relative':continue
            good=(v.depth_conf>0)&self.observations[j]['mask']
            if good.sum()<32:continue
            col=np.zeros(len(self.raw));sl=self.slices[j];n=v.mask.size
            root=np.sqrt(v.depth_conf);scaled=np.divide(self.observations[j]['depth_residual'],root,out=np.zeros_like(root),where=root>0)
            gain=np.maximum(0.,1-scaled**2)
            col[sl.start+2*n:sl.stop]=(v.depth_weight*root*good*gain/v.depth_norm).ravel()*math.sqrt(self.weights[j]/n)
            cols.append(self.scale*col)
        return cols
    def weight_nuisance(self,col):
        return np.asarray(col,float)*self.scale
    def parameter_attribution(self,column):
        d=np.asarray(column,float);contrib=self.residual*d
        # Per-face derivative energy and residual alignment; unassigned rows
        # are reported but cannot establish a local semantic feature.
        total=max(float(d@d),1e-14);out=[]
        for f in np.unique(self.face_ids):
            ix=self.face_ids==f;energy=float(d[ix]@d[ix])
            if energy/total<.025:continue
            track=self.tracks.get(int(f),{})
            out.append(dict(face=int(f),track_id=track.get('id'),track_confident=track.get('stable',False),track_history_groups=track.get('history_groups',0),influence=energy/total,misfit_alignment=float(contrib[ix].sum()),
                            visible_groups=len(self.visible.get(int(f),())),residual_groups=len(self.error_faces.get(int(f),()))))
        out.sort(key=lambda x:-abs(x['misfit_alignment']))
        group_energy=[float(d[self.row_group==k]@d[self.row_group==k])/total for k in range(len(self.groups))]
        # Only attribution to real visible faces can favor local refinement.
        local=sum(abs(e['misfit_alignment']) for e in out if e['face']>=0 and e['visible_groups']>=2)
        return dict(faces=out[:8],group_energy=group_energy,local_evidence=float(local),total_gradient=float(contrib.sum()))
    def authorize(self,J,N,tol=.015,min_group_fraction=.025):
        """Jointly project shape residual AND shape Jacobian off nuisance.
        SVD modes need independent viewing-group support, not just a large
        total singular value. Weak modes are explicitly reported, not edited.
        """
        J,r,nuisance_rank=project_nuisance(J,N,self.residual)
        U,s,V=np.linalg.svd(J,full_matrices=False)
        modes=[];keep=[]
        for k,val in enumerate(s):
            energy=[float(U[self.row_group==g,k]@U[self.row_group==g,k]) for g in range(len(self.groups))]
            group_support=sum(x>=min_group_fraction for x in energy)
            authorized=bool(val>max(tol,float(s[0])*.015) and group_support>=2)
            modes.append(dict(singular=float(val),groups=group_support,authorized=authorized,group_energy=energy,direction=V[k].tolist()))
            keep.append(authorized)
        keep=np.asarray(keep,bool)
        # The decomposition is useful even if no mode is authorized.
        proj=U[:,keep].T@r;explain=float(proj@proj);remaining=float(max(0.,r@r-explain));energy=float(r@r)
        report=dict(nuisance_rank=nuisance_rank,projected_residual_energy=energy,projected_fraction=energy/max(float(self.residual@self.residual),1e-12),explained_energy=explain,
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
    def route(self,*,trusted,commit_authorized,numeric_info,pose_ambiguous=False,min_score=.035):
        loc=self.localization();strong_groups=sum(any(self.scores[j]>min_score for j in g) for g in self.groups)
        reason='no_supported_structural_residual'
        eligible=False
        last=numeric_info[-1] if numeric_info else {}
        # With estimated perspective poses, a local structural proposal is
        # allowed only if the same residual survives removal of uncertain
        # camera modes, with independent evidence in at least three groups.
        camera_supported=trusted or (last.get('nuisance_rank',0)>0 and last.get('projected_fraction',0)>.70 and strong_groups>=3)
        if pose_ambiguous or not camera_supported:reason='pose_or_camera_uncertainty'
        elif not commit_authorized:reason='no_independent_audit'
        elif strong_groups<2 or not loc['localized_faces']:reason='insufficient_independent_local_evidence'
        elif not numeric_info or not any(x.get('rank',0)>0 for x in numeric_info):reason='needs_parameterization_or_observability_review'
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
                    continuous_rank=last.get('rank',0),continuous_unexplained_fraction=last.get('unexplained_fraction'),**loc)
