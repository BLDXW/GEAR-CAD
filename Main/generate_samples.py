"""Rebuild synthetic samples without downloading or uploading user data."""
from pathlib import Path
import tempfile, shutil, json
from run import case
import numpy as np
from photo import demo

def generate():
    root=Path(__file__).resolve().parent/'samples'
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        demo(temp/'plate',True)
        (temp/'depth').mkdir()
        cfg=dict(stock_mm=[40,30,8],eps=.12,features=[])
        for n in 'AB':
            roi,fit,audit=case(n)
            item=dict(name=n,roi=roi,fit=[],audit=[])
            for key,views in [('fit',fit),('audit',audit)]:
                for view in views:
                    name=n+view.group
                    np.save(temp/'depth'/(name+'.npy'),view.depth.astype('float32'))
                    item[key].append(dict(file=name+'.npy',scale=10,group=name))
            cfg['features'].append(item)
        (temp/'depth'/'depth.json').write_text(json.dumps(cfg,indent=2))
        for folder in ('plate','depth'):
            dest=root/folder
            dest.mkdir(parents=True,exist_ok=True)
            for f in (temp/folder).iterdir():
                if f.is_file() and not (dest/f.name).exists():
                    shutil.copyfile(f,dest/f.name)

if __name__=='__main__':
    generate()

