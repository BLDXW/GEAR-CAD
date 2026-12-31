"""Write a small, score-blind list of reproducible single-case calls. Never launch."""
import json,hashlib,sys
from pathlib import Path

def design(frozen,stem):
    checks=json.loads((frozen/'checksums.json').read_bytes())
    def verify(p):
        key=p.relative_to(frozen).as_posix()
        if hashlib.sha256(p.read_bytes()).hexdigest()!=checks[key]:raise ValueError(key)
    manifest=frozen/'observations/manifest.json'
    verify(manifest)
    ids={r['stem'] for r in json.loads(manifest.read_bytes())}
    if stem not in ids or Path(stem).name!=stem:raise ValueError('invalid case')
    photos=frozen/'observations/cases'/stem/'photos'
    for i in range(4):
        for d in (photos,photos/'masks'):verify(d/f'view{i}.png')
    case=frozen/'reports/cases'/stem
    code=case/'initial_code.py'
    if not code.exists():
        if code.relative_to(frozen).as_posix() in checks:raise FileNotFoundError(code)
        return dict(stem=stem,status='no_code',runs=[])
    verify(code)
    args=[str(photos),'--benchcad','--cadquery',str(code)]
    paired=(case/'initial.step').exists()
    if paired:
        verify(case/'initial.step');args.extend(['--initial-step',str(case/'initial.step')])
    elif (case/'initial.step').relative_to(frozen).as_posix() in checks:raise FileNotFoundError('initial.step')
    runs=[]
    for variant,seconds,flags in [('fixed',180,['--analysis-only']),('pose',180,['--no-numeric']),
                                  ('shape',180,['--no-pose']),('joint',180,[]),('short',60,[])]:
        runs.append(dict(variant=variant,argv=args+['--refine-seconds',str(seconds)]+flags))
    return dict(stem=stem,status='paired' if paired else 'admission_extension',runs=runs)
if __name__=='__main__':
    print(json.dumps(design(Path(sys.argv[1]),sys.argv[2]),indent=2))
