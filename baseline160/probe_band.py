from pathlib import Path
import json,sys
from direct12 import View,mesh
import cadquery as cq
import numpy as np,cv2
from observation13 import robust_channels
if __name__=='__main__':
    root,data,pilot=map(Path,sys.argv[1:4])
    for family in sys.argv[4:]:
     folder,=list((root/'cases').glob(family+'_[0-9]*'))
     photos=data/'cases'/folder.name/'photos'
     for step in [folder/'initial.step',folder/'final.step',pilot/family/'gear/result.step']:
        if not step.is_file():continue
        t=mesh(cq.importers.importStep(str(step)).val())
        rows=[]
        for i,v in enumerate(json.loads((folder/'native/gear/registered_views.json').read_bytes())['views']):
            v.update(image=str(photos/f'view{i}.png'),mask=str(photos/'masks'/f'view{i}.png'))
            view=View(v,maxsize=256)
            a=view.evaluate(t,np.eye(3));m=a['mask'];o=view.mask
            def loss(x):return (m^x).sum()/(m|x).sum()
            rows.append([loss(o),loss(cv2.erode(o.astype('uint8'),np.ones((3,3),np.uint8))>0),*robust_channels(view,a)[:2]])
        print(family,step.name,np.round(np.mean(rows[:3],axis=0),4),np.round(rows[-1],4),flush=True)
