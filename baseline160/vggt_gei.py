"""VGGT-1B -> fit-only GEI observations. No audit frames here."""
import argparse, hashlib, json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import numpy as np
from gei import Atom,bootstrap

SHA='d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0'
URL='https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt'

def prepare(paths):
    from PIL import Image, ImageOps
    images=[]; boxes=[]; maps=[]
    for path in paths:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            w,h=im.size
            s=518/max(w,h)
            a,b=max(1,round(w*s)),max(1,round(h*s))
            x,y=(518-a)//2,(518-b)//2
            canvas=Image.new('RGB',(518,518))
            canvas.paste(im.resize((a,b),Image.Resampling.BICUBIC),(x,y))
            images.append(np.array(canvas))
            boxes.append([x,y,x+a,y+b])
            maps.append([[a/w,0,x+(a/w-1)/2],[0,b/h,y+(b/h-1)/2],[0,0,1]])
    return np.stack(images),np.array(boxes),np.array(maps)

_prediction_session=ContextVar("gear_vggt_session",default=None)

@contextmanager
def inference_session():
    """Reuse one checked model during a single multi-batch registration."""
    token=_prediction_session.set({})
    try:yield
    finally:_prediction_session.reset(token)

def predict(images,path,device):
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    session=_prediction_session.get()
    key=(str(path.resolve()),device)
    model=session.get(key) if session is not None else None
    if model is None:
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            torch.hub.download_url_to_file(URL,str(path),hash_prefix=SHA)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
                raise ValueError('Expected official facebook/VGGT-1B model.pt. Check file integrity.')
        print('Inference device:',device,flush=True)
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        model=VGGT(enable_point=False,enable_track=False)
        state={k:v for k,v in state.items() if not k.startswith(('point_head.','track_head.'))}
        model.load_state_dict(state,strict=True,assign=True)
        del state
        model.eval().to(device)
        if session is not None:session[key]=model
    x=torch.from_numpy(images).permute(0,3,1,2).float().div_(255).to(device)
    with torch.inference_mode():
        with torch.autocast('cuda',enabled=device=='cuda',
                dtype=torch.bfloat16 if device=='cuda' and torch.cuda.is_bf16_supported() else torch.float16):
            pred=model(x)
        E,K=pose_encoding_to_extri_intri(pred['pose_enc'].float(),x.shape[-2:])
    return [v[0].float().cpu().numpy() for v in (K,E,pred['depth'][...,0],pred['depth_conf'])]

def save(path,names,images,boxes,A,K,E,D,C):
    n,h,w,_=images.shape
    if n<2 or len(names)!=n or K.shape!=(n,3,3) or E.shape!=(n,3,4) or D.shape!=C.shape or D.shape!=(n,h,w):
        raise ValueError('shape mismatch')
    if not np.isfinite(K).all() or not np.isfinite(E).all() or np.any(K[:,[0,1],[0,1]]<=0):
        raise ValueError('invalid cameras')
    valid=np.isfinite(D)&(D>0)&np.isfinite(C)&(C>0)
    for i,(x,y,u,v) in enumerate(boxes):
        valid[i,:y]=False;valid[i,v:]=False;valid[i,:,:x]=False;valid[i,:,u:]=False
        if not valid[i].any(): raise ValueError('empty view')
    np.savez_compressed(path,names=names,rgb=images,A=A,K=K,K_original=np.linalg.solve(A,K),
        R=E[:,:,:3],t=E[:,:,3],depth=D,confidence=C,valid=valid)

def evidence(path,stride=24,ba_path=None):
    if stride<1: raise ValueError('stride')
    with np.load(path,allow_pickle=False) as f:
        names,K,R,t,D,C,V=[f[k] for k in ('names','K','R','t','depth','confidence','valid')]
    if ba_path:
        with np.load(ba_path,allow_pickle=False) as b:
            if b['cache_sha'].item()!=hashlib.sha256(Path(path).read_bytes()).hexdigest():
                raise ValueError('wrong BA cache')
            R,t=b['R'],b['t']
    rows=[]; obs={}; pixels={}; cameras={}
    for i,name in enumerate(names.tolist()):
        cameras[name]=(K[i],R[i],t[i])
        # Relative, bounded weights. No interpretation as calibrated probabilities.
        low,high=np.percentile(C[i][V[i]],[10,90])
        y,x=np.where(V[i,::stride,::stride])
        if not len(y): raise ValueError('reduce stride')
        for u,v in zip(x*stride,y*stride):
            key=f'{i}/{u}/{v}'
            q=1. if high==low else .25+.75*float(np.clip((C[i,v,u]-low)/(high-low),0,1))
            from quality import consistency
            q=max(.02,q*consistency(i,u,v,D,V,K,R,t))
            rows.append(Atom(key,name,name,'unassigned',key,'depth',q))
            pixels[key]=[int(u),int(v)];obs[key]=float(D[i,v,u])
    return rows,obs,pixels,cameras

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--images',type=Path,default=Path('photos'))
    p.add_argument('--out',type=Path,default=Path('output'))
    p.add_argument('--weights',type=Path,default=(Path(__file__).resolve().parent.parent/'weights/model.pt'))
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--ba',type=Path)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--stride',type=int,default=24)
    a=p.parse_args()
    cache=a.out/'observations.npz'
    if not a.reuse:
        paths=sorted(x for x in a.images.iterdir() if x.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} and x.is_file())
        if len(paths)<2: p.error('Place at least two fit photos in '+str(a.images))
        if cache.exists(): p.error('Choose a new --out folder for new images or --reuse for cached data.')
        a.out.mkdir(exist_ok=True,parents=True)
        rgb,b,A=prepare(paths)
        save(cache,[x.name for x in paths],rgb,b,A,*predict(rgb,a.weights,a.device))
    rows,obs,pix,cams=evidence(cache,a.stride,a.ba)
    records=bootstrap(rows,obs,pix,cams)
    for record,row in zip(records,rows):
        record.update(relative_quality=row.weight,direct=False)
    
    (a.out/('gei_ba.json' if a.ba else 'gei.json')).write_text(json.dumps(records,ensure_ascii=False,allow_nan=False),encoding='utf8')
    print(len(records),'relative-scale GEI points in',a.out)
if __name__=='__main__': main()
