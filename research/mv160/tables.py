"""Post-processing only. Never imported by render, design, fit or matched workers."""
import csv,json,collections
import numpy as np
from statistics import mean
read=lambda p:json.loads(p.read_bytes())
EPS=.0001
METRICS=['iou','aligned_iou128_approx','aligned_solid64','cd_aligned','cd_unaligned','fscore_1pct','fscore_2pct','hausdorff95','valid']

def one(root,g,mode,score,pilot=False):
    arm=g.split("_",1)[-1]
    name=mode+'_'+g
    folder=root/name
    meta=read(folder/'snapshot.json')
    p=meta['point']
    cost=meta.get('cutoff_cost',p)
    rep=read(folder/'native/report.json')
    wall=read(root/('wall_'+g)/'native/report.json')
    events=wall['events'][:p['events']]
    info={} if pilot else read(root/('diag_'+arm)/'information.json')
    i,f,c=[score[k]['iou'] for k in ('initial','final','candidate')]
    full=mode=='wall' or meta['evaluations']==read(root/('wall_'+g)/'snapshot.json')['evaluations']
    q=np.array(p['q'])
    angle=float(np.degrees(np.arccos(np.clip((np.trace(p['R'])-1)/2,-1,1))))
    moved=bool(angle>1e-5 or np.any(q) or p['source'])
    rollback=bool(moved and not meta['accepted'])
    tags=[]
    if f<i-EPS and mean(rep['fit_final'])<mean(rep['fit_before']) and mean(rep['audit_final'])<mean(rep['audit_before']):
        tags.append('loss_down_iou_down')
    if rollback and c>i+EPS:tags.append('missed_gain')
    if rollback and c<i-EPS:tags.append('protected')
    if not moved:tags.append('no_update')
    if p['amb']:tags.append('pose_ambiguous')
    if angle>1e-5 and score['pose_only']<i-EPS:tags.append('harmful_pose_endpoint')
    if np.any(q) and score['shape_only']<i-EPS:tags.append('harmful_shape_endpoint')
    if full and wall['time_budget_reached']:tags.append('budget')
    if full and wall['convergence_status'] in ('stalled','iteration_limit'):tags.append(wall['convergence_status'])
    if not full:tags.append('truncated_prefix')
    fields=info.get('fields',[])
    if fields and not p['source']:
        # Use host field order, never the order of a selected solver block.
        host=info.get('host_fields',fields)
        if len(q)==len(host):
            changed=[j for j,x in enumerate(fields) if abs(q[host.index(x)])>1e-5]
            if any(info['leverage'][j]<.9 for j in changed):tags.append('weak_at_start')
            if any(info['pose_reduced']['sensitivity'][j]<.7*info['raw']['sensitivity'][j] for j in changed):
                tags.append('pose_coupled_at_start')
    if info.get('effective_rank',0)<len(fields):tags.append('rank_deficit')
    e=score['initial']['euler']
    mismatch=e is not None and score['reference_euler'] is not None and e!=score['reference_euler']
    if mismatch:tags.append('offline_topology_mismatch')
    if mismatch and full and wall['structural_evidence']['eligible']:tags.append('structural_review')
    row=dict(family=root.name,arm=arm,version='ECHO 1.1' if pilot or g.startswith('echo11_') else '1.6.0',mode=mode,fit_views=len(rep['fit_before']),audit_views=len(rep['audit_before']),
        initial_band='lt50' if i<.5 else '50_80' if i<.8 else '80_90' if i<.9 else 'ge90',
        **{k+'_'+m:score[k][m] for k in ('initial','final','candidate') for m in METRICS},
        gain=f-i,degraded=f<i-EPS,large_degradation=f<i-.05,improved=f>i+EPS,
        below50=f<.5,cross_up=i<.5<=f,cross_down=f<.5<=i,ge80=f>=.8,ge90=f>=.9,
        pose_only=score['pose_only'],shape_only=score['shape_only'],interaction=score['interaction'],
        aligned_disagreement=abs(score['final']['aligned_solid64']-score['final']['aligned_iou128_approx']),
        angle=angle,ambiguous=p['amb'],solver_calls=cost['solves'],cad_builds=cost['builds'],renders=cost['renders'],
        evaluations=meta['evaluations'],last_complete_update_checkpoint=p['n'],candidate_changed=moved,
        accepted=meta['accepted'],rollbacks=int(rollback),no_update=not moved,missed_gain='missed_gain' in tags,
        loss_discordance='loss_down_iou_down' in tags,topology_mismatch=mismatch,
        before_fit=mean(rep['fit_before']),after_fit=mean(rep['fit_final']),candidate_fit=mean(rep['candidate_fit_scores']),
        before_audit=mean(rep['audit_before']),after_audit=mean(rep['audit_final']),candidate_audit=mean(meta['candidate_audit']),
        stop=wall['convergence_status'] if full else 'evaluation_cutoff',
        budget_reached=wall['time_budget_reached'] if full else None,
        veto='|'.join(rep['commit_safeguards'].get('resolved_evidence',{}).get('reasons',[])),
        requested_seconds=meta['original_budget'],run_seconds=meta['wall_seconds'],prefix_seconds=cost['seconds'],checkpoint_seconds=p['seconds'],
        design_seconds=None if pilot else read(root/'plan/complete.json')['seconds'],render_seconds=None if pilot else read(root/'images/complete.json')['seconds'],
        diag_seconds=None if pilot else read(root/('diag_'+arm)/'complete.json')['seconds'],
        api_calls=meta['api_calls'],tokens=meta['tokens'],evidence='|'.join(tags) or 'unclassified')
    for k in ('fit_axes','directed_groups','lambda_min','jac_condition','singular','effective_rank','identifiable_rate',
              'tested_rate','pose_loss','pose_scale_loss','visible_faces','multi_group_faces','assigned_fraction'):
        row[k]=info.get(k)
    retained=[x for x in info.get('sigma',[]) if x>max(.015,.015*max(info['sigma']))]
    row['weakest_kept']=min(retained) if retained else None
    row['kept_condition']=max(retained)/min(retained) if retained else None
    row['native_max_block_rank']=max([x.get('rank',0) for x in events if x['stage']=='numeric'],default=0)
    row['chosen_pose']=next((e['chosen_index'] for e in events if e['stage']=='orientation'),None)
    row['sweep_seconds']=next((e.get('sweep_seconds') for e in events if e['stage']=='orientation_search'),None)
    row['pose_candidates']=next((e.get('evaluated') for e in events if e['stage']=='orientation_search'),None)
    row['review_node']=wall.get('review_node') if full else None
    row['echo_mode']=wall.get('echo_mode') if full else None
    row['discrete_committed']=wall.get('discrete_committed') if full else None
    row['rotation']=json.dumps(p['R'])
    row['parameters']=json.dumps(p['q'])
    row['guard_pass']=rep['commit_safeguards']['allowed']
    row['local_certificate']=rep['commit_safeguards'].get('resolved_evidence',{}).get('local_certificate')
    row['structural_review']=wall['structural_evidence']['eligible'] if full else None
    row['profile_seconds']=sum(x.get('seconds',0.) for e in events if e['stage']=='orientation_search' for x in e.get('profiles',[]))
    blocks=[e for e in events if e['stage']=='numeric' and 'information' in e]
    if blocks:
        H=np.asarray(blocks[-1]['information']['matrix'])
        eig=np.linalg.eigvalsh(H)
        row['last_block_lambda_min']=float(eig[0])
        row['last_block_jac_condition']=float(np.sqrt(eig[-1]/eig[0])) if eig[0]>1e-12 else None
        row['last_block_size']=len(H)
        if 'observable_fraction' in blocks[-1]:
            row['last_block_identifiable_rate']=mean(float(v>=.9) for v in blocks[-1]['observable_fraction'])
    return row

def save(path,rows):
    t=path.with_suffix('.tmp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        if rows:
            fields=list(dict.fromkeys(k for r in rows for k in r))
            w=csv.DictWriter(f,fields)
            w.writeheader()
            w.writerows(rows)
    t.replace(path)

def summarize(rows):
    s=dict(n=len(rows))
    for k in dict.fromkeys(k for row in rows for k in row):
        values=[x[k] for x in rows if isinstance(x.get(k),(float,int))]
        if values:
            s[k+'_mean']=mean(values)
            if len(values)<len(rows):s[k+'_n']=len(values)
    for k in ('solver_calls','rollbacks','api_calls','tokens','missed_gain','cross_up','cross_down'):
        s[k+'_sum']=sum(x[k] for x in rows)
    low=[x for x in rows if x['initial_iou']<.5]
    s['recovery_rate']=mean(x['cross_up'] for x in low) if low else None
    s['p10_final']=float(np.quantile([x['final_iou'] for x in rows],.1))
    return s

def collect(a):
    arms=['base3','near5','info5']
    versions=['v160','echo11']
    rows=[];coverage=[];pairs=[]
    for f in a.cases:
        root=a.out/f
        folder=root/'score'
        complete=(folder/'complete.json').is_file()
        coverage.append(dict(family=f,expected=12,scored=12 if complete else 0,complete=complete))
        if not complete:continue
        for mode in ['wall','matched']:
            part={}
            for v in versions:
                for arm in arms:
                    g=v+'_'+arm
                    x=one(root,g,mode,read(folder/(mode+'_'+g+'.json')))
                    part[v,arm]=x
                    rows.append(x)
            if len({x['initial_iou'] for x in part.values()})!=1:raise ValueError('initial drift')
            if mode=='matched' and len({x['evaluations'] for x in part.values()})!=1:
                raise ValueError('unmatched budget')
            def contrast(key,l,r):
                fields=['gain','degraded','large_degradation','rollbacks','final_cd_aligned',
                        'final_fscore_1pct','final_fscore_2pct','final_hausdorff95','candidate_iou',
                        'loss_discordance','missed_gain','prefix_seconds','evaluations','renders']
                pairs.append(dict(family=f,mode=mode,contrast=key,**{k:l[k]-r[k] for k in fields}))
            for arm in arms:
                contrast('echo11-v160_'+arm,part['echo11',arm],part['v160',arm])
            for v in versions:
                for x,y in [('info5','near5'),('info5','base3'),('near5','base3')]:
                    contrast(v+'_'+x+'-'+y,part[v,x],part[v,y])
    save(a.out/'coverage.csv',coverage)
    save(a.out/'cases.csv',rows)
    save(a.out/'paired.csv',pairs)
    grouped=collections.defaultdict(list)
    for x in rows:grouped[x['version'],x['mode'],x['arm']].append(x)
    save(a.out/'groups.csv',[dict(version=v,mode=m,arm=g,**summarize(group))
                              for (v,m,g),group in grouped.items()])
    result=[]
    for mode,c in sorted(set((p['mode'],p['contrast']) for p in pairs)):
        records=[p for p in pairs if (p['mode'],p['contrast'])==(mode,c)]
        v=np.array([p['gain'] for p in records])
        ci=np.quantile(np.random.default_rng(160).choice(v,(10000,len(v))).mean(axis=1),[.025,.975])
        result.append(dict(mode=mode,contrast=c,n=len(v),wins=int((v>EPS).sum()),losses=int((v<-EPS).sum()),
                           lo=ci[0] if len(v)>1 else None,hi=ci[1] if len(v)>1 else None,
                           **{k:mean(x[k] for x in records) for k in records[0] if k not in ('family','mode','contrast')}))
    save(a.out/'contrasts.csv',result)
    print('Scored',len(rows),'of',12*len(a.cases),flush=True)
