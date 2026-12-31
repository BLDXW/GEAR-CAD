"""Offline Kimi Chat Completions Batch planner. No HTTP, SDK or CAD execution."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

MODEL='kimi-k3.1-pro'
COMPACT=('Use short reasoning. Prioritize a complete single solid named result. '
         'Use named dimensions, compact loops and built-in CadQuery features. '
         'Only import cadquery as cq and math. No IO, commentary or markdown.')
SCHEMA={'type':'json_schema','json_schema':{'name':'cadquery_program','strict':True,
        'schema':{'type':'object','properties':{'code':{'type':'string'}},
                  'required':['code'],'additionalProperties':False}}}
CAPS=(8192,12000,16000)
def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_rows(path):
    rows={}
    for line in Path(path).read_bytes().splitlines():
        if not line.strip():continue
        row=json.loads(line)
        key=row['custom_id']
        if key in rows or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',key):raise ValueError('duplicate or invalid ID')
        rows[key]=row
    return rows

def extract(raw,structured=False):
    if not isinstance(raw,str) or len(raw)>200000:raise ValueError('invalid response')
    if structured:
        obj=json.loads(raw)
        if type(obj)!=dict or set(obj)!={'code'} or not isinstance(obj['code'],str):raise ValueError('schema mismatch')
        return obj['code'].strip()
    match=re.fullmatch(r'\s*' + chr(96)*3 + r'(?:python|py)?\s*\n(.*?)'+chr(96)*3+r'\s*',raw,re.S)
    return (match.group(1) if match else raw).strip()

def classify(row,structured=False):
    res=row.get('response') or {}
    body=res.get('body') or {}
    ch=(body.get('choices') or [{}])[0]
    if res.get('status_code')!=200 or row.get('error'):return 'transport_review',None
    if ch.get('finish_reason')=='length':return 'truncated',None
    if ch.get('finish_reason')!='stop':return 'provider_review',None
    try:
        src=extract((ch.get('message') or {}).get('content'),structured)
        tree=ast.parse(src)
        if not any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets) for n in tree.body):
            raise ValueError('missing result')
    except (SyntaxError,ValueError,RecursionError):return 'format',None
    # This is only syntax. The sole authority for execution is the AST host.
    return 'syntax_complete',src

def request(base,stage,structured):
    b=base['body']
    if b['model']!=MODEL or base['url']!='/v1/chat/completions' or base['method']!='POST':
        raise ValueError('unsupported endpoint/model')
    images=[x for m in b['messages'] if m['role']=='user' and isinstance(m['content'],list)
            for x in m['content'] if x.get('type')=='image_url']
    if not 1<=len(images)<=8 or any(not i['image_url']['url'].startswith('data:image/') for i in images):
        raise ValueError('expected inline composite or representative views')
    if len(images) not in (1,4,5,6,7,8):raise ValueError('expected four to eight views')
    if len(images)==1 and '2x2' not in str(b['messages'][0]['content']):raise ValueError('unverified composite')
    # Frozen four-view request has an explicit camera block. Replace the
    # original fenced-output clause so it cannot conflict with the schema.
    system='\n'.join(m['content'].split('Output ONLY')[0] for m in b['messages'] if m['role']=='system')
    tier=('',' Compress repeated features and finish the base before details.',
          ' Prefer a minimal valid main body with supported holes over uncertain details.')[stage]
    fmt=' Return a JSON object with only the string field code.' if structured else ' Return plain Python only.'
    text='Generate direct CadQuery from the supplied images. '+COMPACT+tier+fmt
    body=dict(model=MODEL,reasoning_effort='low',max_completion_tokens=CAPS[stage],
              messages=[dict(role='system',content=system),dict(role='user',content=[dict(type='text',text=text),*images])])
    if structured:body['response_format']=SCHEMA
    return dict(custom_id='g'+str(stage)+'_'+digest(base['custom_id'].encode())[:28],method='POST',url=base['url'],body=body)

def plan(requests,out,*,prior=None,responses=(),ids=None,budget=0,structured=False,max_calls=106):
    """One immutable shard per planning event. Pending IDs are never reissued.
    Stage 0 is fresh. Frozen failures enter stage 1. Stage 2 is terminal.
    """
    if budget<0 or max_calls<0:raise ValueError('negative budget')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=read_rows(requests)
    history=read_rows(prior) if prior else {}
    if not history.keys()<=base.keys():raise ValueError('foreign prior')
    eligible={k for k,v in history.items() if classify(v)[0] in ('truncated','format')} if prior else set(base)
    selected=set(ids) if ids is not None else eligible
    if not selected<=eligible:raise ValueError('unknown, successful or unconfirmed failure ID')
    stamp=[digest(Path(x).read_bytes()) if x else None for x in (requests,prior)]+[structured,list(CAPS),digest(Path(__file__).read_bytes())]
    db=sqlite3.connect(out/'ledger.sqlite',timeout=5)
    try:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY, data TEXT)')
        first=db.execute('SELECT data FROM state WHERE id=1').fetchone()
        state=json.loads(first[0]) if first else dict(stamp=stamp,attempts={},shards=[])
        if state['stamp']!=stamp:raise ValueError('input or protocol changed; use a new ledger')
        attempts=state['attempts']
        for path in responses:
            for key,row in read_rows(path).items():
                if key not in attempts:raise ValueError('unknown response ID')
                item=attempts[key];h=digest(json.dumps(row,sort_keys=True).encode())
                if item.get('response_hash',h)!=h:raise ValueError('conflicting response')
                status,src=classify(row,structured)
                usage=((row.get('response') or {}).get('body') or {}).get('usage') or {}
                used=usage.get('completion_tokens')
                if used is not None and (type(used)!=int or not 0<=used<=item['cap']):raise ValueError('usage outside reservation')
                item.update(response_hash=h,status=status,used=used)
                if src is not None:item['code']=src
        reserved=sum(v['cap'] for v in attempts.values())
        if reserved>budget or len(attempts)>max_calls:raise ValueError('existing reservations exceed new limit')
        shard=[];payload=[]
        for stem in sorted(selected):
            previous=[a for a in attempts.values() if a['stem']==stem]
            last=max(previous,key=lambda a:a['stage'],default=None)
            if last and last['status'] not in ('truncated','format'):continue
            stage=last['stage']+1 if last else int(prior is not None)
            if stage>=len(CAPS) or len(attempts)>=max_calls or reserved+CAPS[stage]>budget:continue
            req=request(base[stem],stage,structured)
            key=req['custom_id']
            if key in attempts:raise ValueError('request collision')
            encoded=json.dumps(req,ensure_ascii=False,separators=(',',':'))+'\n'
            payload.append(encoded);shard.append(key)
            attempts[key]=dict(stem=stem,stage=stage,cap=CAPS[stage],status='pending')
            reserved+=CAPS[stage]
        if shard:
            data=''.join(payload).encode()
            if len(data)>90_000_000:raise ValueError('shard too large; limit calls or IDs')
            state['shards'].append(dict(ids=shard,sha256=digest(data)))
        db.execute('INSERT OR REPLACE INTO state VALUES (1,?)',(json.dumps(state),))
        db.commit()
        # Rebuild any missing output after interruption between commit and publish.
        # An existing altered shard fails closed.
        for i,part in enumerate(state['shards']):
            path=out/f'plan-{i:03}.jsonl'
            if not path.exists():
                temp=out/f'.{path.name}.{os.getpid()}.tmp'
                with temp.open('wb') as f:
                    for key in part['ids']:
                        a=attempts[key]
                        row=request(base[a['stem']],a['stage'],structured)
                        f.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
                if digest(temp.read_bytes())!=part['sha256']:raise ValueError('non-reproducible shard')
                temp.replace(path)
            if digest(path.read_bytes())!=part['sha256']:raise ValueError('modified shard')
        summary=dict(new_requests=len(shard),reserved_completion=reserved,call_count=len(attempts),
                     available_budget=budget-reserved,shards=len(state['shards']),submitted=False,
                     attempts={k:{j:v for j,v in a.items() if j!='code'} for k,a in attempts.items()})
        for key,a in attempts.items():
            if 'code' in a:
                # Text data, never imported or executed.
                p=out/(key+'.cadquery.txt')
                if p.exists() and p.read_text(encoding='utf8')!=a['code']:raise ValueError('changed response')
                p.write_text(a['code'],encoding='utf8')
        temp=out/f'.summary.{os.getpid()}.tmp'
        temp.write_text(json.dumps(summary,indent=2),encoding='utf8');temp.replace(out/'summary.json')
        return summary
    finally:db.close()

def main(argv):
    p=argparse.ArgumentParser(prog='gear10.py batch',description='Offline only. No submission or generation.')
    p.add_argument('requests',type=Path)
    p.add_argument('--prior',type=Path,help='Frozen result JSONL. Restricts plans to confirmed truncation/format failures.')
    p.add_argument('--responses',type=Path,nargs='*',default=[])
    p.add_argument('--ids',nargs='+')
    p.add_argument('--structured',action='store_true')
    p.add_argument('--budget',type=int,required=True,help='Cumulative reserved completion tokens in this ledger')
    p.add_argument('--max-calls',type=int,default=106)
    p.add_argument('--out',type=Path,required=True)
    result=plan(**vars(p.parse_args(argv)))
    print(json.dumps({k:v for k,v in result.items() if k!='attempts'}))
    return result
