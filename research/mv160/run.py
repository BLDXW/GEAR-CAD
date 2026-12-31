"""One invocation schedules independently resumable, isolated workers."""
import argparse,hashlib,json,os,subprocess,sys,tarfile,time,traceback,zipfile,platform
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path as P
from importlib.metadata import version,PackageNotFoundError
from tempfile import TemporaryDirectory
from contextlib import contextmanager

HERE=P(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
lock=read(HERE/'inputs.json')
sha=lambda b:hashlib.sha256(b).hexdigest()
PANEL='clevis hollow_tube vented_panel t_pipe_fitting l_bracket dog_bone phone_stand gridfinity_bin heat_sink duct_elbow'.split()
def atom(p,data):
    t=p.with_name(p.name+'.tmp')
    t.write_text(json.dumps(data,indent=1,sort_keys=True,allow_nan=False),encoding='utf8')
    t.replace(p)
def digest(p):
    return {x.relative_to(p).as_posix():sha(x.read_bytes()) for x in sorted(p.rglob('*')) if x.is_file() and x!=p/'complete.json'}
def verified(p):
    if not p.exists():return False
    if not (p/'complete.json').is_file() or read(p/'complete.json')['files']!=digest(p):
        raise RuntimeError('damaged checkpoint '+str(p))
    return True
def save_checkpoint(p,op):
    if verified(p):return
    with TemporaryDirectory(dir=p.parent,prefix='.job-') as t:
        tmp=P(t)/'work'
        tmp.mkdir()
        start=time.monotonic()
        op(tmp)
        atom(tmp/'complete.json',dict(files=digest(tmp),seconds=time.monotonic()-start))
        tmp.rename(p)
def seed_bytes(cache,stem):
    names=['cases/'+stem+'/'+x for x in ('initial_code.py','initial.step')]
    if cache.is_dir():return [(cache/n).read_bytes() for n in names]
    with tarfile.open(cache) as t:return [t.extractfile(n).read() for n in names]
def lf(data):
    return data.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
def validate(a):
    manifest=read(HERE/'manifest.json')
    for n,h in manifest.items():
        if sha(lf((HERE/n).read_bytes()))!=h:raise ValueError('LF source mismatch '+n)
    for src in (a.main,a.main.parent/'Main'):
        subprocess.run([sys.executable,'-B','-X','utf8',HERE/'worker.py','preflight',src,HERE,HERE],
                       check=True,env=environment(),timeout=150)

    for name,h in lock['native'].items():
        if sha((a.main/name).read_bytes().replace(b'\r\n',b'\n'))!=h:
            raise ValueError('1.6.0 source mismatch '+name)
    for family in a.cases:
        m=lock['cases'][family]
        b=seed_bytes(a.cache,m['stem'])
        ref=a.data/'cases'/m['stem']/'reference/truth.step'
        if [sha(lf(b[0])),sha(b[1]),sha(ref.read_bytes())]!=[m[k] for k in ('source_lf','step','truth')]:
            raise ValueError('input mismatch '+family)
    print('Verified source, CAD and STEP digests',len(a.cases),flush=True)
def environment():
    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in
        ('API_KEY','TOKEN','GEAR_KEY','MOONSHOT','OPENAI','KIMI','PROXY','PYTHONPATH','PYTHONHOME'))}
    env.update(GEAR_VERSION='1.6.0',PYTHONNOUSERSITE='1',PYTHONHASHSEED='0')
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[k]='1'
    return env
def task(a,family):
    m=lock['cases'][family]
    root=a.out/family
    root.mkdir(exist_ok=True)
    ref=a.data/'cases'/m['stem']/'reference/truth.step'
    def seed(tmp):
        src,step=seed_bytes(a.cache,m['stem'])
        if sha(lf(src))!=m['source_lf'] or sha(step)!=m['step']:raise ValueError('changed seed')
        (tmp/'source.txt').write_bytes(src)
        (tmp/'initial.step').write_bytes(step)
    save_checkpoint(root/'seed',seed)
    def job(name,role,*args):
        def process(tmp):
            print(f'{family} {name}',flush=True)
            upgraded=role in ('wall','matched') and args[0].startswith('echo11_')
            main=a.main.parent/'Main' if upgraded else a.main
            cmd=[sys.executable,'-B','-X','utf8',HERE/'worker.py',role,main,root,tmp,*args]
            env=environment()
            if upgraded:env['GEAR_VERSION']='ECHO'
            log=root/(name+'.log')
            with log.open('w',encoding='utf8') as f:
                r=subprocess.run(list(map(str,cmd)),env=env,stdout=f,stderr=subprocess.STDOUT,
                                 cwd=tmp,timeout=900 if role in ('wall','matched') else 7200)
            if r.returncode:raise RuntimeError(log.read_text(encoding='utf8',errors='replace')[-1800:])
        save_checkpoint(root/name,process)
    plans=read(HERE/'plans.json')
    if family in plans:
        save_checkpoint(root/'plan',lambda tmp:atom(tmp/'design.json',plans[family]))
    else:
        job('plan','plan',1)
    job('images','render',ref)
    arms=['base3','near5','info5']
    j=a.cases.index(family)
    arms=arms[j%3:]+arms[:j%3]
    names=[]
    for i,g in enumerate(arms):
        for v in (['v160','echo11'] if (i+j)%2==0 else ['echo11','v160']):
            name=v+'_'+g
            names.append(name)
            job('wall_'+name,'wall',name,a.seconds)
        job('diag_'+g,'diagnose',g)
    K=min(read(root/('wall_'+x)/'snapshot.json')['evaluations'] for x in names)
    if K<=0:raise ValueError('no common evaluation')
    for g in names:job('matched_'+g,'matched',g,a.seconds,K)
    # All arms and checkpoints frozen for this part before any IoU is computed.
    if sha(ref.read_bytes())!=m['truth']:raise ValueError('changed reference')
    job('score','score',ref,*names)
    print('FROZEN & SCORED',family,flush=True)

def pack(a):
    from tables import collect
    for f in a.cases:
        for p in (a.out/f).glob('*/complete.json'):
            if not p.parent.name.startswith('.'):verified(p.parent)
    collect(a)
    p=a.out/'results.zip'
    with zipfile.ZipFile(p.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for x in sorted(a.out.rglob('*')):
            rel=x.relative_to(a.out)
            if not x.is_file() or any(k.startswith('.') for k in rel.parts):continue
            if len(rel.parts)>1 and (rel.parts[0] not in a.cases or (len(rel.parts)>2 and not (a.out/rel.parts[0]/rel.parts[1]/'complete.json').exists())):continue
            if x.suffix not in ('.json','.csv','.log','.step','.md','.png','.py'):continue
            if len(rel.parts)>1 and rel.parts[1] in ('seed','images'):continue
            if x.name in ('costs.json','analysis.json','initial.step','parameter_graph.json','selected_parameter_graph.json'):continue
            if x.name=='candidate.step' and read(x.parent/'snapshot.json')['accepted']:continue
            if x.name=='result.step' and read(x.parent.parent/'snapshot.json')['accepted'] is False:continue
            z.write(x,rel.as_posix())
    p.with_suffix('.part').replace(p)
    print('PACK',p,flush=True)
@contextmanager
def exclusive(folder):
    with (folder/'.run.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield
def package(k):
    try:return version(k)
    except PackageNotFoundError:return 'unavailable'
def run(a):
    env=dict(stage=a.stage,seconds=a.seconds,cases=a.cases,synthetic=True,
        version=['1.6.0','ECHO 1.1'],manifest=read(HERE/'manifest.json'),workers=a.workers,python=platform.python_version(),
        packages={k:package(k) for k in ('numpy','scipy','cadquery','trimesh','pillow','cadquery-ocp','opencv-python','opencv-python-headless')},
        inputs=sha((HERE/'inputs.json').read_bytes()),scripts={n:sha(lf((HERE/n).read_bytes())) for n in ('run.py','worker.py','tables.py','trace_pair.py','design.py','geometry_metrics.py','solid_check.py')})
    cfg=a.out/'protocol.json'
    if cfg.exists() and env!=read(cfg):raise ValueError('protocol drift, choose new output')
    if not cfg.exists():
        if any(x.name!='.run.lock' for x in a.out.iterdir()):raise ValueError('nonempty foreign output')
        atom(cfg,env)
    if a.pack_only:
        pack(a)
        return
    errors={}
    with ThreadPoolExecutor(a.workers) as pool:
        fs={pool.submit(task,a,f):f for f in a.cases}
        for future in as_completed(fs):
            try:future.result()
            except Exception:
                errors[fs[future]]=traceback.format_exc()
                print(errors[fs[future]],flush=True)
            atom(a.out/'errors.json',errors)
            # Summaries may read only completed, atomic score folders.
            from tables import collect
            collect(a)
    pack(a)
    if errors:raise SystemExit('Incomplete. Run the same command to resume.')
def main():
    p=argparse.ArgumentParser()
    for k in ('data','cache','out'):p.add_argument('--'+k,type=lambda x:P(x).resolve(),required=True)
    p.add_argument('--workers',type=int,default=2,choices=range(1,33))
    p.set_defaults(stage=1,main=HERE/'baseline160')
    p.add_argument('--cases',nargs='+',default=PANEL,choices=sorted(lock['cases']))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--pack-only',action='store_true')
    a=p.parse_args()
    if len(set(a.cases))!=len(a.cases):p.error('repeated cases')
    if set(a.cases)&set(PANEL) and set(a.cases)-set(PANEL):p.error('keep validation disjoint')
    for x in (a.main.parent,a.data,a.cache):
        if a.out==x or x in a.out.parents:p.error('output inside an input')
    a.seconds=8 if a.smoke else 180
    validate(a)
    if a.check:return
    if a.pack_only and not (a.out/'protocol.json').is_file():p.error('no existing run')
    a.out.mkdir(parents=True,exist_ok=True)
    with exclusive(a.out):run(a)
if __name__=='__main__':main()

