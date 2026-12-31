"""Bounded local diagnostic. Each source is data for the AST VM in a fresh process."""
import csv,json,subprocess,sys,time
from pathlib import Path

def replay(src):
    from direct12 import ParametricCAD
    model=ParametricCAD(src.read_text(encoding='utf8'))
    return dict(fields=[v[0] for v in model.fields],locked=model.locked,
                faces=len(model.initial.Faces()),**model.replay_certificate)

if __name__=='__main__':
    if sys.argv[1]=='--child':
        try:print(json.dumps(replay(Path(sys.argv[2]))))
        except Exception as exc:print(json.dumps({'error':type(exc).__name__+': '+str(exc)[:300]}))
    else:
        root=Path(sys.argv[1])
        out=Path(sys.argv[2])
        for row in csv.DictReader((root/'cases.csv').open(encoding='utf-8-sig')):
            if not row['initial_execution_error']:continue
            src=root/'cases'/row['stem']/'initial_code.py'
            start=time.monotonic()
            try:
                proc=subprocess.run([sys.executable,'-X','utf8',__file__,'--child',str(src)],timeout=150,capture_output=True,text=True,encoding='utf8')
                info=json.loads(proc.stdout.strip().splitlines()[-1])
            except subprocess.TimeoutExpired:info={'error':'timeout'}
            except Exception as exc:info={'error':str(exc)}
            info.update(stem=row['stem'],original=row['initial_execution_error'],seconds=round(time.monotonic()-start,2))
            with out.open('a',encoding='utf8') as f:print(json.dumps(info),file=f)
            print(info,flush=True)
