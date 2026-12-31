"""Reproducible LF-only single-file release. No images, secrets or seed CAD."""
import io,json,zipfile,base64,hashlib,textwrap
from pathlib import Path as P
from run import HERE,lock,lf,sha

ROOT=HERE.parents[1]
FILES=['inputs.json','plans.json','run.py','tables.py','trace_pair.py','worker.py',
       'geometry_metrics.py','design.py','solid_check.py']
def build():
    payload={k:lf((HERE/k).read_bytes()) for k in FILES}
    for folder in ['baseline160','Main']:
        for k,h in (lock['native'] if folder=='baseline160' else dict.fromkeys([*lock['native'],'echo_preview.py','pattern11.py'])).items():
            data=lf((ROOT/folder/k).read_bytes())
            if folder=='baseline160' and sha(data)!=h:raise ValueError('altered baseline '+k)
            payload[folder+'/'+k]=data
    for name,b in payload.items():
        if name.endswith('.py'):compile(b,name,'exec')
    manifest={n:sha(b) for n,b in sorted(payload.items())}
    payload['manifest.json']=json.dumps(manifest,indent=2).encode()
    stream=io.BytesIO()
    with zipfile.ZipFile(stream,'w') as z:
        for n,b in sorted(payload.items()):
            z.writestr(zipfile.ZipInfo(n),b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    body=stream.getvalue()
    program="""# GEAR-CAD 1.6.0 x ECHO 1.1. Run with GEAR_bench_venv/bin/python -B
import sys,os,base64,hashlib,zipfile,tempfile,subprocess,io
from pathlib import Path
blob=base64.b64decode('''
PAYLOAD
''')
if hashlib.sha256(blob).hexdigest()!='ARCHIVE_SHA':raise ValueError('corrupt payload')
home=Path(os.environ.get('GEAR_HOME','.')).resolve()
args=sys.argv[1:]
default='GEAR_ECHO11_smoke' if '--smoke' in args else 'GEAR_ECHO11_S1'
for k,var,folder in [('cache','GEAR_CACHE','GEAR150_Final'),('data','GEAR_DATA','BenchCAD106'),('out','GEAR_OUT',default)]:
    if '--'+k not in args:args.extend(['--'+k,os.environ.get(var,str(home/folder))])
if '--workers' not in args:args.extend(['--workers',os.environ.get('GEAR_WORKERS','2')])
with tempfile.TemporaryDirectory(prefix='gearecho11-') as tmp:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:z.extractall(tmp)
    sys.exit(subprocess.call([sys.executable,'-B','-X','utf8',str(Path(tmp)/'run.py'),*args]))
""".replace('ARCHIVE_SHA',sha(body)).replace('PAYLOAD',base64.encodebytes(body).decode())
    dest=ROOT/'delivery'
    dest.mkdir(exist_ok=True)
    out=dest/'GEAR_ECHO11.sh'
    shell="""#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export GEAR_HOME="$(cd -- "${GEAR_HOME:-$PWD}" && pwd -P)"
py="$GEAR_HOME/GEAR_bench_venv/bin/python"
if [ ! -x "$py" ]; then
    printf 'Missing executable: %s\\n' "$py" >&2
    exit 127
fi
unset PYTHONHOME PYTHONPATH GEAR_VERSION
export PYTHONNOUSERSITE=1
exec "$py" -B -X utf8 - "$@" <<'GEAR_EMBEDDED'
"""
    out.write_bytes(lf((shell+program+"\nGEAR_EMBEDDED\n").encode()))
    (dest/'SHA256SUMS.txt').write_bytes((sha(out.read_bytes())+'  '+out.name+'\n').encode())
    (dest/'sources_lf.json').write_bytes(payload['manifest.json'])
    print(out,sha(out.read_bytes()))
if __name__=='__main__':build()
