"""Offline causal probes. Only synthetic fit images are used by the demo."""
import random,json
import numpy as np,cv2
from bridge43 import extract

def packet(rows,target,seed,case='full'):
    rng=random.Random(seed)
    imgs=[]; views=[]; expected={}
    for i,r in enumerate(rows[:2]):
        uid='v'+str(i)
        im=cv2.cvtColor(r['image'],cv2.COLOR_GRAY2BGR)
        h,w=im.shape[:2]
        scale=min(1,384/max(h,w))
        im=cv2.resize(im,None,fx=scale,fy=scale)
        ids=rng.sample(['m','n'],2)
        colors=rng.sample(['red','blue'],2)
        marks=[]
        if case=='permute': ids.reverse()
        if case=='repaint': colors.reverse()
        for j,(name,f) in enumerate(r['records'].items()):
            xy=[round(z*scale) for z in f['uv']]
            c=colors[j]
            cv2.circle(im,tuple(xy),6,(0,0,255) if c=='red' else (255,0,0),-1)
            a=dict(id=ids[j],pixel=xy)
            if case!='no_geometry':
                a['center_mm']=[round(z,2) for z in f['xyr'][:2]]
                a['scatter_mm']=round(f['scatter'],3)
            marks.append(a)
            if name==target: expected[uid]=dict(id=ids[j],color=c)
        if case=='conflict' and i==1:
            for m in marks: m['center_mm'][0]+=7
        if case=='no_image': im[:]=128
        rng.shuffle(marks)
        imgs.append(cv2.imencode('.png',im)[1].tobytes())
        views.append(dict(id=uid,candidates=marks))
    if case=='reverse':
        views.reverse();imgs.reverse()
    req=dict(views=views,target_xy_mm=[10,15] if target=='A' else [30,15],
             instruction='Each image has two colored markers. Pixel origin top left. Select the marker within 0.5 mm of target in each view using center_mm. Read its color from pixels. If geometry missing, color hidden, or a view has no unique match, return {"abstain":true}. Else return JSON keyed by view id, each value {"id":marker id,"color":"red" or "blue"}.')
    if case in ('no_geometry','no_image','conflict'): expected={'abstain':True}
    return req,imgs,expected

def reference(req,images,limit):
    result={}
    for v,buf in zip(req['views'],images):
        hits=[c for c in v['candidates'] if 'center_mm' in c and
              np.linalg.norm(np.subtract(c['center_mm'],req['target_xy_mm']))<=.5]
        if len(hits)!=1:return {'abstain':True},None
        x,y=hits[0]['pixel']
        b,g,r=map(int,cv2.imdecode(np.frombuffer(buf,np.uint8),1)[y,x])
        if abs(r-b)<50:return {'abstain':True},None
        result[v['id']]=dict(id=hits[0]['id'],color='red' if r>b else 'blue')
    return result,None

def benchmark(rows,provider,repeat=1):
    data=[]
    for seed in range(repeat):
        for case in ['full','retarget','reverse','permute','repaint','no_geometry','no_image','conflict']:
            req,imgs,expected=packet(rows,'B' if case=='retarget' else 'A',seed,case)
            try:
                ans,usage=provider(req,imgs,128)
                ok=ans==expected
                abstained=ans=={'abstain':True}
            except Exception:
                ok=False;usage=None;abstained=None
            data.append(dict(case=case,seed=seed,passed=ok,abstained=abstained,usage=usage))
    return data

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('scene')
    parser.add_argument('--local-model')
    args=parser.parse_args()
    call=reference
    if args.local_model:
        from local_model import provider
        call=provider(args.local_model)
    print(json.dumps(benchmark(extract(args.scene),call),indent=2))
