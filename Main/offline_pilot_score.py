"""Development diagnostics only. Snapshot every output before accessing truth."""
from pathlib import Path
import csv,hashlib,json,sys
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(reports,data,pilot,out):
    from benchcad_core.scoring.iou import iou_step_vs_step
    cases={r['family']:r for r in csv.DictReader((reports/'cases.csv').open(encoding='utf-8-sig'))}
    locked={}
    for path in sorted(pilot.iterdir()):
        folder=path/'gear'
        report=json.loads((folder/'report.json').read_bytes())
        assert report['status'] in ('accept','rollback') and report['additional_api_calls']==0
        row=cases[path.name]
        assert digest(folder/'initial.py')==digest(reports/'cases'/row['stem']/'initial_code.py')
        locked[path.name]={k:digest(folder/k) for k in ('initial.step','result.step','report.json')}
    assert len(locked)==4
    out.mkdir(exist_ok=True)
    (out/'locked.json').write_text(json.dumps(locked,indent=2))
    with (out/'pilot.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['family','status','convergence','reason','initial_local','final_local','gain','initial_142','final_142','renders','tried','fields'])
        for name,hashes in locked.items():
            row=cases[name]
            folder=pilot/name/'gear'
            assert all(digest(folder/k)==v for k,v in hashes.items())
            x=json.loads((folder/'report.json').read_bytes())
            ref=data/'cases'/row['stem']/'reference/truth.step'
            a,b=[iou_step_vs_step(folder/k,ref) for k in ('initial.step','result.step')]
            if min(a,b)<=0:raise ValueError('check local scoring')
            w.writerow([name,x['status'],x['convergence_status'],','.join(x['commit_safeguards'].get('resolved_evidence',{}).get('reasons',[])),a,b,b-a,row['initial_iou'],row['final_iou'],sum(z['renders'] for z in x['observation_cache']),x['attempted_parameter_count'],x['parameter_count']])
            f.flush()
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
