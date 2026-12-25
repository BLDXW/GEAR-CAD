import unittest,tempfile,json
from pathlib import Path
from copy import deepcopy
import numpy as np
from PIL import Image
from evidence11 import BoxBores,Observation,FRONTS,Unsupported
from refine11 import support_stage,gate,run,cluster_views
from information import reduced
from solid09 import camera,render,mesh,build


def fixture():
 return [{'id':'stock','op':'box','p':{'w':100.,'l':50.,'x':0.,'y':0.,'z':-10.,'h':20.}}, {'id':'hole1','op':'cut_cylinder','p':{'r':4.,'x':-25.,'y':0.,'z':-11.,'h':22.}}, {'id':'hole2','op':'cut_cylinder','p':{'r':4.,'x':25.,'y':0.,'z':-11.,'h':22.}}]

class TestAdaptive11(unittest.TestCase):
 def test_dependency_and_exact_keep(self):
  p=fixture();a=BoxBores(p);self.assertEqual(a.program(a.q),p)
  q=a.q.copy();q[1]=.4;z=a.program(q)
  self.assertEqual(z[0]['p']['w'],100.)
  self.assertAlmostEqual(z[1]['p']['z'],z[0]['p']['z']-1)
  self.assertAlmostEqual(z[1]['p']['h'],z[0]['p']['h']+2)
  self.assertEqual(z[1]['p']['x'],p[1]['p']['x'])
  q=a.q.copy();q[3]=.49;self.assertFalse(a.valid(q))
 def test_partial_bores_rejected(self):
  p=fixture();p[1]['p']['h']=5
  with self.assertRaises(Unsupported):BoxBores(p)
 def test_matrix_prior(self):
  J=np.array([[1.,0.],[0.,1.],[1.,1.]])
  N=np.array([[1.,0.],[0.,1.],[1.,1.]])
  a,_=reduced(J,N,np.ones(3),0.,1e-8);self.assertLess(np.linalg.norm(a),1e-8)
  b,_=reduced(J,N,np.ones(3),np.diag([10.,0.]),1e-8);self.assertGreater(np.linalg.norm(b[:,0]),.5);self.assertLess(np.linalg.norm(b[:,1]),1e-8)
 def test_gate_protects_outline(self):
  def m(loss,iou,edge):return dict(loss=loss,views=[dict(mask_iou=iou,outer_iou=iou,edge_error=edge)])
  b=m(.5,.8,.1);c=m(.3,.78,.04)
  self.assertEqual(gate(b,c,b,c),(False,'protected_outline'))
  self.assertEqual(gate(b,b,b,b),(False,'fit_not_significant'))
 def test_correlated_split(self):
  a=BoxBores(fixture());v=dict(projection='orthographic',front=(1,1,1),group='1')
  with self.assertRaises(Unsupported):cluster_views([v.copy()],[v.copy()],a)
 def test_orthographic_native_and_negative_control(self):
  with tempfile.TemporaryDirectory() as tmp:
   t=Path(tmp);p=fixture();mod=BoxBores(p);truth=np.array([.66,.46,.048,-.167,0,.048,.167,0]);views=[]
   # Rasterize independent observations once; no reference plan is supplied to run().
   for i,front in enumerate(FRONTS):
    x=t/f'image{i}.png';m=t/f'mask{i}.png';dummy=np.zeros((256,256),np.uint8);dummy[45:210,45:210]=255
    Image.fromarray(dummy).save(m);Image.fromarray(np.full((256,256,3),255,np.uint8)).save(x)
    item=dict(image=str(x),mask=str(m),width=256,height=256,group=str(i),split='audit' if i==3 else 'fit',projection='orthographic',front=front,parallel_scale=.55)
    v=Observation(item,mod);mask,edges,_=v.render(truth);rgb=np.full((256,256,3),255,np.uint8);rgb[mask]=[77,137,135];rgb[edges]=[255,0,0]
    Image.fromarray(mask.astype('uint8')*255).save(m);Image.fromarray(rgb).save(x);views.append(item)
   s=t/'scene.json';s.write_text(json.dumps(dict(initial=p,views=views,camera_calibration='trusted')))
   r=run(s,t/'bad');self.assertEqual(r['status'],'accept',r.get('reason'));self.assertGreater(r['fit_metrics']['candidate']['mask_iou'],.9)
   self.assertTrue((t/'bad'/'result.step').is_file());self.assertTrue((t/'bad'/'transactions.sqlite').is_file())
   s.write_text(json.dumps(dict(initial=mod.program(truth),views=views,camera_calibration='trusted')))
   r=run(s,t/'correct');self.assertNotEqual(r['status'],'accept');self.assertEqual(r['features'],mod.program(truth))
 def test_perspective_raster_silhouette(self):
  with tempfile.TemporaryDirectory() as tmp:
   t=Path(tmp);p=fixture();a=BoxBores(p)
   v=camera([180,-150,180],[0,0,0]);im=render(mesh(build(p)),v)
   Image.fromarray(im).save(t/'im.png');Image.fromarray((im>0).astype('uint8')*255).save(t/'mask.png')
   v.update(image=str(t/'im.png'),mask=str(t/'mask.png'),group='f',split='fit')
   o=Observation(v,a);self.assertGreater(o.measures(a.q)['mask_iou'],.95)

if __name__=='__main__':unittest.main()
