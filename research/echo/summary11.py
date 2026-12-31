"""Summarize only completed decisions with post-hoc scores. No solver imports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def row(folder):
    stamp=read(folder/'completed.json')
    report=read(folder/'gear/report.json')
    metrics=read(folder/'posthoc.json')
    for file,expected in stamp['outputs'].items():
        blob=(folder/file).read_bytes()
        if file.endswith(('.json','.py')):
            blob=blob.replace(b'\r\n',b'\n')
        if hashlib.sha256(blob).hexdigest()!=expected:
            raise ValueError(f'modified artifact {folder/file}')
    for name,sha in metrics['step_sha256'].items():
        if stamp['outputs'][f'gear/{name}.step']!=sha:
            raise ValueError(f'wrong score file {folder}')
    if metrics['family']!=folder.parent.name or report['additional_api_calls']!=0:
        raise ValueError('not an offline matched case')
    events=report['events']
    pose=next((x for x in events if x['stage']=='orientation'),{})
    numeric=[x for x in events if x['stage']=='numeric' and x.get('information')]
    axes=next((x for x in events if x['stage']=='pattern'),{})
    result=dict(family=metrics['family'],arm=folder.name.split('_')[0],
        external_example='proposal' in stamp['lock']['inputs'],decision=report['status'],
        outcome=report['refinement_outcome'],node=report['review_node'],mode=report['echo_mode'],
        reason=report['structural_route_reason'],stop=report['convergence_status'],
        gate_reasons=','.join(report['commit_safeguards'].get('resolved_evidence',{}).get('reasons',[])),
        fit_before=mean(report['fit_before']),fit_after_pose=report['structural_evidence']['after_pose'],
        fit_after_numeric=report['review_preview']['B_after_geometry']['fit_loss'],
        fit_candidate=mean(report['candidate_fit_scores']),fit_final=mean(report['fit_final']),
        audit_before=mean(report['audit_before']),audit_candidate=mean(report['candidate_audit_scores']),
        audit_final=mean(report['audit_final']),pose_index=pose.get('chosen_index'),
        pose_ambiguous=report['pose_ambiguous'],parameters=report['parameter_count'],
        attempted=report['attempted_parameter_count'],numeric_blocks=len(numeric),
        projected_rank=None,rank_fraction=None,condition_J=None,lambda_min=None,
        original_count=axes.get('original'),observed_count=axes.get('count'),
        discrete_trials=axes.get('trials'),held_out_votes=axes.get('leave_one_axis_out'),
        pattern_decision=axes.get('decision'),discrete_commit=report['discrete_committed'],
        cached_view_renders=sum(v['renders'] for v in report['observation_cache']),
        run_seconds=stamp['seconds'],api_calls=0,paid_tokens=0,**report['stage_seconds'])
    if numeric:
        last=numeric[-1]
        eig=np.maximum(np.linalg.eigvalsh(last['information']['matrix']),0)
        cond=np.sqrt(eig[-1]/eig[0]) if eig[0]>1e-12 else None
        result.update(projected_rank=last['rank'],rank_fraction=last['rank']/len(eig),
                      condition_J=cond,lambda_min=eig[0])
    for stage in ('initial','result'):
        for name in ('iou64','cd_aligned','fscore_1pct','fscore_2pct','hausdorff95'):
            result[stage+'_'+name]=metrics[stage][name]
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    jobs=sorted(args.folder.glob('*/*/completed.json'))
    if not jobs:raise ValueError('no completed jobs')
    rows=[row(j.parent) for j in jobs]
    with args.output.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['family'],r['arm'],r['outcome'],round(r['result_iou64'],4))


if __name__=='__main__':
    main()

