"""Non-algorithmic cleanup controls; all offline."""
import tempfile,unittest,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from direct12 import ParametricCAD,mesh,normalized,posed_triangles,View
from observation13 import EvidenceFrame
from test_consolidated13 import pinhole_fixture
import gear10

class Cleanup(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.p=Path(tmp.name)
        self.model=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,10).faces(">Z").workplane().hole(8,3)')
    def test_shared_pose_transform_equivalence(self):
        tri=mesh(self.model.initial);R=Rotation.from_euler('z',17,degrees=True).as_matrix()
        a=posed_triangles(tri,R,True)
        np.testing.assert_array_equal(a,normalized(np.asarray(tri)@R.T))
        self.assertIs(a,posed_triangles(tri,R,True));self.assertFalse(a.flags.writeable)
        b=posed_triangles(tri,R,False)
        np.testing.assert_array_equal(b,np.asarray(tri)@R.T)
        self.assertIs(b,posed_triangles(tri,R,False))
        c=posed_triangles(tri,np.eye(3),True);self.assertIsNot(a,c);self.assertEqual(len(tri._posed_cache),2)
        raw=np.asarray(tri).copy();x=posed_triangles(raw,R);raw+=1
        y=posed_triangles(raw,R);self.assertFalse(np.array_equal(x,y))
    def test_segmented_attribution_matches_reference(self):
        v=[View(pinhole_fixture(self.model.initial,self.p,eye,index=i)) for i,eye in enumerate([[8,6,75],[-15,10,75],[10,-16,75]])]
        F=EvidenceFrame(self.model.initial,v,[1/3]*3,[[0],[1],[2]],np.eye(3))
        rng=np.random.default_rng(13);d=rng.normal(size=len(F.raw));ref=float(d@d)
        a=F.parameter_attribution(d)
        np.testing.assert_allclose(a['group_energy'],[d[F.row_group==g]@d[F.row_group==g]/ref for g in range(3)],rtol=1e-12)
        for row in a['faces']:
            ix=F.face_ids==row['face']
            self.assertAlmostEqual(row['influence'],float(d[ix]@d[ix]/ref),places=12)
            self.assertAlmostEqual(row['misfit_alignment'],float((F.residual[ix]*d[ix]).sum()),places=10)
    def test_source_mode_uses_native_unless_requested(self):
        cfg={'refinement_mode':'legacy09'}
        self.assertEqual(gear10.refinement_mode(cfg,SimpleNamespace()),'native13')
        self.assertEqual(cfg['source_refinement_mode'],'legacy09')
        self.assertEqual(gear10.refinement_mode({'refinement_mode':'native13'},SimpleNamespace(legacy_refine=True)),'legacy09')
        self.assertEqual(gear10.refinement_mode({'refinement_mode':'legacy09'},SimpleNamespace(adaptive11=True)),'adaptive11')
        self.assertEqual(gear10.refinement_mode({'refinement_mode':'legacy09'},SimpleNamespace(analysis_only=True,legacy_refine=True)),'native13')
    def test_scene_loader(self):
        f=self.p/'scene.json';f.write_text(json.dumps(dict(views=[dict(image='one.png',mask='mask.png',depth_npz='d.npz')])))
        cfg=gear10.read_registered(f)
        self.assertEqual(cfg['views'][0]['depth_npz'],str(self.p/'d.npz'))
        self.assertEqual(cfg['views'][0]['image'],str(self.p/'one.png'))
    def test_certified_replay_reuses_original_shape(self):
        from craft091 import fixture,convert
        from solid09 import build
        from analysis13 import legacy_plan_source,certified_equal
        p=convert(fixture());shape=build(p)
        with patch('solid09.build',side_effect=AssertionError('redundant BRep build')):
            code,mapping,original=legacy_plan_source(p,shape=shape)
        self.assertIs(original,shape);self.assertTrue(certified_equal(shape,ParametricCAD(code).initial))
        self.assertIn('hole.r',mapping)
if __name__=='__main__':unittest.main()
