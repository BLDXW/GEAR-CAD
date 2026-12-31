"""Read-only analysis of frozen reports, never called by generation/refinement."""
import collections,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import cv2

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(out,rows):
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def indexed(rows,key):
    d={row[key]:row for row in rows}
    if len(d)!=len(rows):raise ValueError('duplicate ID')
    return d
def complexity(photos):
    # Image-only complexity proxy. No reference CAD or reasoning text.
    measurements=[]
    for i in range(4):
        m=cv2.imread(str(photos/'masks'/f'view{i}.png'),0)>127
        e=cv2.Canny(cv2.imread(str(photos/f'view{i}.png'),0),35,90)>0
        er=cv2.erode(m.astype('uint8'),np.ones((5,5),np.uint8))>0
        contours,_=cv2.findContours(m.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        measurements.append((sum(cv2.arcLength(c,True) for c in contours)+(er&e).sum())/np.sqrt(m.sum()))
    return float(np.mean(measurements))
def main(root,data,out):
    r=root/'reports';inv=read(r/'inventory.json')
    byid=indexed(inv['rows'],'stem')
    raw=indexed(list(map(json.loads,(root/'outputs.jsonl').read_bytes().splitlines())),'custom_id')
    req=indexed(list(map(json.loads,(root/'requests.jsonl').read_bytes().splitlines())),'custom_id')
    cases=indexed(list(csv.DictReader((r/'cases.csv').open(encoding='utf-8-sig'))),'stem')
    assert len(raw)==106 and raw.keys()==req.keys()==cases.keys()==byid.keys()
    assert sha(root/'requests.jsonl')==inv['request_sha256']
    tokens=[];details=[]
    for k,row in cases.items():
        entry=byid[k];folder=r/'cases'/k
        assert (sha(folder/'initial_code.py') if (folder/'initial_code.py').exists() else None)==entry['source_sha256']
        for rel,digest in entry['observation_hashes'].items():
            assert rel in {f'photos/{x}view{i}.png' for x in ('','masks/') for i in range(4)}
            assert sha(data/'cases'/k/rel)==digest,(k,rel)
        resp=raw[k]['response'];b=resp['body'];choice=b['choices'][0]
        u=b['usage'];n=u['completion_tokens'];t=u['completion_tokens_details']['reasoning_tokens']
        assert [n,t]==[int(row[x]) for x in ('completion_tokens','reasoning_tokens')]
        assert resp['status_code']==200 and choice['finish_reason']==row['finish_reason']
        msg=choice['message']['content'] or ''
        code=folder/'initial_code.py'
        if code.exists():assert code.read_text(encoding='utf8').strip() in msg
        else:assert not msg
        tokens.append(dict(stem=k,group=row['status'],finish=choice['finish_reason'],effort=req[k]['body']['reasoning_effort'],
            cap=req[k]['body']['max_completion_tokens'],prompt=u['prompt_tokens'],completion=n,reasoning=t,
            nonreasoning=n-t,content_chars=len(msg),complexity=round(complexity(data/'cases'/k/'photos'),4),source_sha=entry['source_sha256']))
        if row['status']!='complete':continue
        g=folder/'native/gear';x=read(g/'report.json');graph=read(g/'parameter_graph.json')
        ev=x['events'];nu=[a for a in ev if a['stage']=='numeric'];se=x['structural_evidence']
        angle=np.degrees(np.arccos(np.clip((np.trace(x['rotation'])-1)/2,-1,1)))
        gain=float(row['delta_iou']);group='改善' if gain>.0001 else '退化' if gain<-.0001 else '持平'
        fit=np.subtract(x['fit_before'],x['fit_final']);audit=np.subtract(x['audit_before'],x['audit_final'])
        count=x['parameter_count'];attempted=x['attempted_parameter_count']
        ratios=[a['trust_ratio'] for a in nu if a.get('trust_ratio') is not None]
        notes=[]
        if not count:notes.append('无可编辑参数')
        if attempted<count:notes.append('未遍历全部参数')
        if x['time_budget_reached']:notes.append('超时前仍有更新' if nu and nu[-1].get('accepted') else '预算截止')
        if not x['numeric_solver_called'] and count:notes.append('无授权求解')
        if x['pose_ambiguous']:notes.append('姿态歧义')
        if angle>.1:notes.append('姿态与尺寸需拆分' if x['numeric_committed'] else '仅姿态')
        if se['eligible']:notes.append('局部残差待复查')
        if se.get('profile_unresolved_parameters'):notes.append('剖面未定位')
        if any(t<=0 for t in ratios):notes.append('线性预测失配')
        if group=='退化':notes.append('代理与评分反向')
        if x['status']=='rollback':notes.append('候选回退' if x['numeric_candidate_accepted'] else '无通过更新')
        if not notes:notes.append('观察到连续参数增益' if gain>.0001 else '检查分辨率与饱和')
        details.append(dict(stem=k,group=group,initial=float(row['initial_iou']),final=float(row['final_iou']),delta=gain,
            cd_aligned_gain=float(row['initial_cd_aligned'])-float(row['final_cd_aligned']),aligned128_gain=float(row['final_aligned_iou128_approx'])-float(row['initial_aligned_iou128_approx']),
            angle_deg=round(angle,3),pose_ambiguous=x['pose_ambiguous'],fit0=np.mean(x['fit_before']),fit_gain=fit.mean(),worst_fit_gain=fit.min(),audit_gain=audit.mean(),
            discovered=graph.get('discovered_field_count',count),parameters=count,attempted=attempted,rank=se.get('continuous_rank'),
            unexplained=se.get('continuous_unexplained_fraction'),profiles='|'.join(se.get('profile_unresolved_parameters',[])),
            passes=len(nu),accepted=sum(bool(a.get('accepted')) for a in nu),derivative_probes=sum(a.get('derivative_attempted',0) for a in nu),
            renders=sum(o['renders'] for o in x['observation_cache']),negative_rho=sum(t<=0 for t in ratios),
            seconds=float(row['refinement_seconds']),timeout=x['time_budget_reached'],route=se['eligible'],reason=se['reason'],outcome=x['refinement_outcome'],
            convergence=x['convergence_status'],note='；'.join(notes)))
    write(out/'tokens106.csv',tokens);write(out/'diagnosis66.csv',details)
    stats={}
    for name,sub in [('all',details)]+[(n,[d for d in details if d['group']==n]) for n in ('改善','持平','退化')]+[(n,[d for d in details if d[n]]) for n in ('timeout','route')]:
        stats[name]=dict(n=len(sub),group=collections.Counter(d['group'] for d in sub),**{k:round(float(np.mean([d[k] for d in sub])),6) for k in ('initial','final','delta','parameters','fit_gain','audit_gain','seconds','renders')},
            **{k:sum(d[k] for d in sub) for k in ('timeout','route','pose_ambiguous','negative_rho')},
            partial=sum(d['attempted']<d['parameters'] for d in sub),no_fields=sum(not d['parameters'] for d in sub),rotated=sum(d['angle_deg']>.1 for d in sub),
            profiles=sum(bool(d['profiles']) for d in sub),aligned_up=sum(d['aligned128_gain']>0 for d in sub),outcome=collections.Counter(d['outcome'] for d in sub))
    for status in ('stop','length'):
        sub=[d for d in tokens if d['finish']==status]
        stats[status]=dict(n=len(sub),**{k:sum(d[k] for d in sub) for k in ('completion','reasoning','nonreasoning','content_chars')},
            complexity=np.median([d['complexity'] for d in sub]),visible_quantiles=np.percentile([d['nonreasoning'] for d in sub],[10,50,90,100]).tolist())
    stats['quartiles']=[(len(rows),sum(d['finish']=='length' for d in rows)) for rows in np.array_split(sorted(tokens,key=lambda d:d['complexity']),4)]
    assert [stats[n]['n'] for n in ('改善','持平','退化')]==[36,18,12]
    (out/'statistics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2,default=int),encoding='utf8')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
