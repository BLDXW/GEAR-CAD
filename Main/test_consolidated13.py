"""Cache, depth and stable identity checks; analytic fixtures only."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import cadquery as cq
from scipy.spatial.transform import Rotation
from direct12 import View,ParametricCAD,mesh,render_evidence,refine
from analysis13 import raster_face_ids,FaceTracker
from observation13 import EvidenceFrame,view_loss
from solid09 import camera

def pinhole_fixture(shape,path,eye,index=0,split='fit',depth_source='metric',depth_factor=1.):
    v=camera(eye,[0,0,0]);v['K']=(np.diag([.25,.25,1])@np.array(v['K'])).tolist()
    v.update(width=96,height=96,size=(96,96),projection='pinhole',split=split,group=str(index))
    im,_,dep=render_evidence(mesh(shape),v,return_depth=True)
    a=path/f'i{index}.png';b=path/f'm{index}.png';c=path/f'd{index}.npz'
    Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b)
    np.savez_compressed(c,depth=dep*depth_factor,confidence=(im>0).astype(np.float32))
    v.update(image=str(a),mask=str(b))
    if depth_source:v.update(depth_npz=str(c),depth_scale=1.,depth_source=depth_source)
    return v

class Consolidated(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
        self.base=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,10).faces(">Z").workplane().hole(10,3)')
        self.target=ParametricCAD(self.base.source.replace('hole(10,3)','hole(10,7)'))
    def test_single_render_cache_and_no_stale_pose(self):
        v=View(pinhole_fixture(self.target.initial,self.p,[15,12,80]));tri=mesh(self.base.initial);R=np.eye(3)
        state=v.evaluate(tri,R);view_loss(v,tri,R);v.predict(tri,R);v.residual(tri,R);ids=raster_face_ids(self.base.initial,v,R,triangles=tri)
        self.assertEqual(v.renders,1);self.assertGreaterEqual(v.cache_hits,4);self.assertTrue(np.array_equal(ids>=0,state['mask']))
        self.assertFalse(state['mask'].flags.writeable)
        v.evaluate(tri,Rotation.from_euler('z',12,degrees=True).as_matrix());self.assertEqual(v.renders,2)
        cam=dict(v.v);cam['t']=np.asarray(cam['t'])+np.array([1,0,0]);v.evaluate(tri,R,cam);self.assertEqual(v.renders,3)
        v.evaluate(tri,R);self.assertEqual(v.renders,3);self.assertLessEqual(len(v._cache),v.cache_size)
    def test_metric_depth_reveals_blind_depth_error(self):
        v=View(pinhole_fixture(self.target.initial,self.p,[8,6,80]));R=np.eye(3)
        wrong=v.evaluate(mesh(self.base.initial),R);correct=v.evaluate(mesh(self.target.initial),R)
        self.assertGreater(np.linalg.norm(wrong['depth_residual']),.05)
        self.assertLess(np.linalg.norm(correct['depth_residual']),1e-4)
        self.assertGreater(wrong['merit'],correct['merit'])
        F=EvidenceFrame(self.base.initial,[v],[1.],[[0]],R)
        self.assertEqual(len(F.relative_depth_nuisance()),0);self.assertGreater(np.linalg.norm(F.residual[-v.mask.size:]),0)
    def test_estimated_depth_gauge_and_confidence(self):
        v=View(pinhole_fixture(self.target.initial,self.p,[8,6,80],depth_source='estimated_vggt',depth_factor=2.))
        s=v.evaluate(mesh(self.target.initial),np.eye(3))
        self.assertAlmostEqual(v.depth_bias,-np.log(2),places=5)
        self.assertLess(np.linalg.norm(s['depth_residual']),1e-4)
        F=EvidenceFrame(self.target.initial,[v],[1.],[[0]],np.eye(3))
        N=F.relative_depth_nuisance();self.assertEqual(len(N),1)
        _,_,singular,_,rp,info=F.authorize(N[0][:,None],np.column_stack(N))
        self.assertEqual(len(singular),0);self.assertEqual(info['nuisance_rank'],1)
        # An unreliable depth map has no bearing on the silhouette path.
        q=pinhole_fixture(self.target.initial,self.p,[8,6,80],index=1)
        with np.load(q['depth_npz']) as z:d=z['depth']
        np.savez_compressed(q['depth_npz'],depth=d,confidence=np.zeros_like(d))
        bad=View(q);self.assertIsNone(bad.depth_obs);self.assertTrue(np.isfinite(bad.evaluate(mesh(self.target.initial),np.eye(3))['merit']))
    def test_track_id_and_ambiguity(self):
        tracker=FaceTracker(self.base.initial)
        old={x['id'] for x in tracker.snapshot().values()};tracker.update(self.target.initial)
        tracks=tracker.snapshot()
        self.assertGreaterEqual(sum(t['stable'] for t in tracks.values()),5)
        self.assertTrue(all(t['id'] in old for t in tracks.values() if t['stable']))
        d=tracker.desc[0];self.assertEqual(FaceTracker.match([d,d],[d,d]),{})
    def test_pinhole_depth_in_numeric_authorization(self):
        items=[pinhole_fixture(self.target.initial,self.p,eye,index=i,split='audit' if i==3 else 'fit',depth_source=None if i==3 else 'metric') for i,eye in enumerate([[8,6,80],[-15,10,75],[10,-16,75],[-12,-15,75]])]
        q,R,report=refine(self.base,items,trusted=True,iterations=2,max_seconds=45)
        self.assertEqual(report['additional_api_calls'],0)
        self.assertTrue(report['numeric_solver_called'])
        self.assertGreater(sum(x['cache_hits'] for x in report['observation_cache']),0)
        self.assertTrue(any(x['depth']=='metric' for x in report['observation_cache']))
        self.assertTrue(any('parameter_attribution' in x for x in report['events'] if x['stage']=='numeric'))
if __name__=='__main__':unittest.main()
