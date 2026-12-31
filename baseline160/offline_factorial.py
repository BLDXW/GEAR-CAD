"""Offline attribution ONLY. Uses frozen STEP pairs, never imports a solver."""
from pathlib import Path
import json,sys,csv
import numpy as np
from benchcad_core.scoring.iou import _load_normalized_mesh,_vox_dense

def vox(mesh,R):
    if np.allclose(R,np.eye(3)):return _vox_dense(mesh.voxelized(pitch=1/64).fill(),68)
    m=mesh.copy()
    xyz=np.asarray(m.vertices)@np.asarray(R).T
    m.vertices=(xyz-(xyz.min(0)+xyz.max(0))/2)/np.ptp(xyz,axis=0).max()+.5
    return _vox_dense(m.voxelized(pitch=1/64).fill(),68)

def run(root,dataset,out):
    rows=list(csv.DictReader((root/'cases.csv').open(encoding='utf-8-sig')))
    with out.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['family','initial','pose_only','shape_only','both','pose_shapley','shape_shapley','interaction','endpoint_max_diff'])
        for r in rows:
            if float(r['delta_iou'] or 0)>=-.0001:continue
            folder=root/'cases'/r['stem']
            R=np.array(json.loads((folder/'native/gear/report.json').read_bytes())['rotation'])
            a,b=[_load_normalized_mesh(folder/(name+'.step')) for name in ('initial','final')]
            # Freeze all variants before reading any reference.
            variants=[vox(a,np.eye(3)),vox(a,R),vox(b,R.T),vox(b,np.eye(3))]
            truth=vox(_load_normalized_mesh(dataset/'cases'/r['stem']/'reference/truth.step'),np.eye(3))
            i,p,s,t=[float((v&truth).sum()/(v|truth).sum()) for v in variants]
            row=[r['family'],i,p,s,t,(p-i+t-s)/2,(s-i+t-p)/2,t-p-s+i,max(abs(i-float(r['initial_iou'])),abs(t-float(r['final_iou'])))]
            w.writerow(row);f.flush();print(row,flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
