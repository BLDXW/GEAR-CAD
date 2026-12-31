"""Diagnostics of fixed geometries only. No reference CAD or scoring imports."""
from pathlib import Path
import csv,sys,json
import cadquery as cq
import numpy as np
from direct12 import View,mesh
from observation13 import robust_channels
def run(root,data,out,families):
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(['family','variant','depth','split','merit','interior','mask_far','edge_far','ambiguity_band','visible_faces'])
        for family in families:
            folder,=list((root/'cases').glob(family+'_[0-9]*'))
            photos=data/'cases'/folder.name/'photos'
            items=json.loads((folder/'native/gear/registered_views.json').read_bytes())['views']
            for i,v in enumerate(items):v.update(image=str(photos/f'view{i}.png'),mask=str(photos/'masks'/f'view{i}.png'))
            for variant in ('initial','final'):
                t=mesh(cq.importers.importStep(str(folder/(variant+'.step'))).val())
                for legacy in (True,False):
                    for split in ('fit','audit'):
                        rows=[]
                        for v in items:
                            if v['split']!=split:continue
                            view=View(dict(v,legacy_ortho_depth=legacy))
                            a=view.evaluate(t,np.eye(3))
                            rows.append([a['merit'],a['interior_loss'],*robust_channels(view,a),len(np.unique(a['ids']))-1])
                        w.writerow([family,variant,'legacy' if legacy else 'ray',split,*np.mean(rows,axis=0)])
                        f.flush()
if __name__=='__main__':run(*map(Path,sys.argv[1:4]),sys.argv[4:])
