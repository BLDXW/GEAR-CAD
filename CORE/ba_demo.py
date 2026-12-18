import numpy as np
from ba import refine,project,poses

def scene():
    rng=np.random.default_rng(36)
    K=np.tile([[520.,0,259],[0,520.,259],[0,0,1]],(3,1,1))
    R=np.tile(np.eye(3),(3,1,1))
    t=np.array([[0.,0.,0.],[-.6,0,0],[0,-.4,0]])
    X=rng.uniform([-1,-1,3],[1,1,6],(36,3))
    uv=project(K,R,t,X)[0]+rng.normal(0,.15,(3,36,2))
    r,s=poses(R,t,rng.normal(0,.008,11))
    return K,r,s,uv
if __name__=='__main__':
    b=refine(*scene(),sigma=.15)
    print('held tracks median/p90 px',b['before_px'],b['after_px'])
