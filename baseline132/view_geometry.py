import cv2, numpy as np
from gei import finite
FRONTS=((1,1,1),(-1,-1,-1),(-1,1,-1),(1,-1,1))
def edge(labels):
    e=np.zeros(labels.shape,bool);e[1:]|=labels[1:]!=labels[:-1];e[:,1:]|=labels[:,1:]!=labels[:,:-1];return e

def dist(e):return cv2.distanceTransform((~e).astype('uint8'),cv2.DIST_L2,5)
def basis(front):
    d=finite(front);d/=np.linalg.norm(d);u=np.cross(d,[0.,0.,1.]);
    if np.linalg.norm(u)<1e-9:u=np.array([1.,0,0])
    u/=np.linalg.norm(u);v=np.cross(d,u);v/=np.linalg.norm(v);return u,v,d

