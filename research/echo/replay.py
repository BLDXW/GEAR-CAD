"""Offline demonstration with fixed inputs. Deliberately no reference path."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DATA=ROOT.parent/'GEAR-CAD/results/pilot160/duct_elbow'
EXAMPLE=HERE/'fit_only_example.json'


def block_network(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
        raise PermissionError('offline replay')


def main():
    sys.addaudithook(block_network)
    for key,expected in json.loads((HERE/'replay_inputs.json').read_bytes()).items():
        path=EXAMPLE if key=='proposal' else DATA/key
        data=path.read_bytes()
        if path.suffix!='.png':data=data.replace(b'\r\n',b'\n')
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError('Frozen input mismatch '+key)
    sys.path.insert(0,str(ROOT/'Main'))
    import gear10
    out=ROOT/'results'/datetime.now().strftime('demo_%Y%m%d_%H%M%S_%f')
    report=gear10.main([str(DATA/'images/info5.json'),'--cadquery',str(DATA/'seed/source.txt'),
                        '--out',str(out),'--structural-candidate',str(EXAMPLE)])
    print('Fit-only example supplied externally. No online model.')
    print('Route',report.get('echo_mode'),'decision',report['status'],
          'structural commit',report.get('structural_committed'))
    if report.get('additional_api_calls')!=0 or not report.get('structural_committed'):
        raise SystemExit('Replay did not reproduce the expected offline decision. Inspect '+str(out))


if __name__=='__main__':
    main()
