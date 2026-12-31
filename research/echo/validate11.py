"""Offline local diagnostics. Keep reference scoring separate from proposal selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from replay import ROOT, HERE, EXAMPLE, block_network


def digest(path):
    data=path.read_bytes()
    if path.suffix in ('.txt','.py','.json'):
        data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('family')
    parser.add_argument('--arms',choices=['base3','near5','info5'],nargs='+',default=['info5'])
    parser.add_argument('--output',type=Path,default=ROOT/'results/v11')
    parser.add_argument('--example',action='store_true',help='Use frozen external answer with its original input only')
    args=parser.parse_args()
    if args.example and (args.family!='duct_elbow' or args.arms!=['info5']):
        parser.error('the external example requires the original scene')
    if not args.family.isidentifier():parser.error('invalid family')
    sys.addaudithook(block_network)
    sys.path.insert(0,str(ROOT/'Main'))
    import gear10
    data=ROOT.parent/'GEAR-CAD/results/pilot160'/args.family
    source=data/'seed/source.txt'
    manifest={p.name:digest(p) for p in sorted((ROOT/'Main').glob('*.py'))}
    for arm in args.arms:
        scene=data/'images'/(arm+'.json')
        inputs=[source,scene]+[scene.parent/v[k] for v in json.loads(scene.read_bytes())['views']
                           for k in ('image','mask','depth_npz') if k in v]
        hashes={x.relative_to(data).as_posix():digest(x) for x in inputs}
        if args.example:
            hashes['proposal']=digest(EXAMPLE)
            if hashes!=json.loads((HERE/'replay_inputs.json').read_bytes()):
                raise ValueError('frozen example input mismatch')
        lock=dict(files=manifest,inputs=hashes)
        out=args.output.resolve()/args.family/(arm+('_example' if args.example else ''))
        if out.exists():
            marker=out/'completed.json'
            if not marker.is_file():
                raise ValueError(f'Incomplete case preserved at {out}. Choose a fresh output directory.')
            record=json.loads(marker.read_bytes())
            if (record['lock']!=lock or any(digest(out/k)!=v for k,v in record['outputs'].items())):
                raise ValueError('source, observation or result changed. Choose a new output directory.')
            print('Verified, skipped',out)
            continue
        cmd=[str(scene),'--cadquery',str(source),'--out',str(out),'--refine-seconds','180']
        if args.example:cmd+=['--structural-candidate',str(EXAMPLE)]
        t=time.monotonic()
        r=gear10.main(cmd)
        if r.get('status') not in ('accept','rollback') or r.get('additional_api_calls')!=0:
            raise RuntimeError('unexpected decision or network attempt')
        record=dict(lock=lock,seconds=time.monotonic()-t,
            outputs={k:digest(out/k) for k in ('gear/initial.step','gear/result.step','gear/report.json','gear/refined.py')})
        tmp=out/'completed.tmp'
        tmp.write_text(json.dumps(record,indent=2),encoding='utf8')
        os.replace(tmp,out/'completed.json')
        print('Offline',arm,r['status'],r['echo_mode'],r['review_node'],r['refinement_outcome'],flush=True)


if __name__=='__main__':
    main()

