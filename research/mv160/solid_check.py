"""Secondary offline alignment check using shared-grid filled mesh voxels."""
import numpy as np
from geometry_metrics import normalize

def aligned_solid64(pred,truth,stats):
    _,pc,pr=normalize(pred,12)
    _,tc,tr=normalize(truth,34)
    a,b=pred.copy(),truth.copy()
    a.vertices=((pred.vertices-pc)/pr)@np.asarray(stats['alignment_rotation']).T+np.asarray(stats['alignment_translation'])
    b.vertices=(truth.vertices-tc)/tr
    lo=np.minimum(a.bounds[0],b.bounds[0])
    hi=np.maximum(a.bounds[1],b.bounds[1])
    pitch=float(max(hi-lo)/60)
    def raster(m):
        m.vertices=m.vertices-(lo+hi)/2
        vox=m.voxelized(pitch=pitch).fill()
        points=np.rint(vox.points/pitch).astype(int)+32
        if len(points)==0 or points.min()<0 or points.max()>63:raise ValueError('aligned voxel extent')
        v=np.zeros((64,64,64),bool)
        v[tuple(points.T)]=True
        return v
    va,vb=raster(a),raster(b)
    return dict(aligned_solid64=float((va&vb).sum()/(va|vb).sum()),
                pred_voxels=int(va.sum()),reference_voxels=int(vb.sum()))

