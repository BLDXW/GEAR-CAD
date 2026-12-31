"""Read-only post-hoc scoring of frozen STEP artifacts. No solver import."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'Main'))
from offline_factorial import vox, _load_normalized_mesh


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('family')
    parser.add_argument('gear',type=Path)
    parser.add_argument('--data',type=Path,default=Path('D:/BenchCAD/BenchCAD106'))
    parser.add_argument('--protocol',type=Path,default=ROOT.parent/'GEAR-CAD/research/mv160')
    args=parser.parse_args()
    folder=args.gear.resolve()
    report=json.loads((folder/'report.json').read_bytes())
    if report.get('edition')!='ECHO' or report.get('status') not in ('accept','rollback'):
        raise ValueError('requires a completed ECHO decision')
    frozen={k:sha(folder/f'{k}.step') for k in ('initial','result')}
    sys.path.append(str(args.protocol.resolve()))
    from geometry_metrics import aligned
    lock=json.loads((args.protocol/'inputs.json').read_bytes())['cases'][args.family]
    ref=args.data/'cases'/lock['stem']/'reference/truth.step'
    if sha(ref)!=lock['truth']:raise ValueError('reference hash mismatch')
    truth=_load_normalized_mesh(ref)
    target=vox(truth,np.eye(3))
    results=dict(family=args.family,step_sha256=frozen,reference_sha256=lock['truth'],
                 decision=report['status'],route=report['echo_mode'],calls=report['additional_api_calls'])
    for k,digest in frozen.items():
        path=folder/f'{k}.step'
        if k=='result' and frozen['initial']==digest:
            results[k]=results['initial']
            continue
        mesh=_load_normalized_mesh(path)
        pred=vox(mesh,np.eye(3))
        iou=float((target&pred).sum()/(target|pred).sum())
        print(k, 'IoU64',iou,flush=True)
        results[k]=dict(iou64=iou,**aligned(mesh,truth))
        if sha(path)!=digest:raise ValueError('STEP changed during scoring')
    (folder.parent/'posthoc.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
