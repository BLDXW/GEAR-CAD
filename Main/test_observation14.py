"""P1-P3 tests. No API, benchmark truth used only to render synthetic observations."""
import tempfile,time,unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from direct12 import ParametricCAD,View,mesh,pose_geometry_difference,profile_coordinate
from observation13 import EvidenceFrame,pose_change_authorized,profile_identifiability,transition_evidence
from test_consolidated13 import pinhole_fixture

class JointEvidence14(unittest.TestCase):
    def test_geometric_symmetry_not_silhouette_symmetry(self):
        m=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,20,8)')
        n=ParametricCAD(m.source+'.faces(">Y").workplane().hole(6,3)')
        R=Rotation.from_euler('z',180,degrees=True).as_matrix()
        self.assertLess(pose_geometry_difference(m.initial,np.eye(3),R),1e-8)
        self.assertGreater(pose_geometry_difference(n.initial,np.eye(3),R),.001)
    def test_large_pose_needs_discriminating_evidence(self):
        a=dict(oppose_groups=[],envelope_groups=[],metric_groups=[],inner_groups=[])
        self.assertFalse(pose_change_authorized(a,180)[0])
        self.assertTrue(pose_change_authorized(dict(a,envelope_groups=[0,1]),120)[0])
        self.assertFalse(pose_change_authorized(dict(a,inner_groups=[0]),180)[0])
        self.assertFalse(pose_change_authorized(dict(a,inner_groups=[0,1]),180,ambiguous=True)[0])
        self.assertFalse(pose_change_authorized(dict(a,envelope_groups=[0,1],oppose_groups=[2]),120)[0])
    def test_profile_distinguishes_flat_monotone_bounded(self):
        tbl=lambda yy:[dict(offset=d,cost=v) for d,v in zip([-.4,-.2,0,.2,.4],yy)]
        self.assertEqual(profile_identifiability(tbl([1,1,1,1,1]))['status'],'flat_or_no_gain')
        self.assertEqual(profile_identifiability(tbl([1,.95,.9,.8,.7]))['status'],'direction_only')
        self.assertEqual(profile_identifiability(tbl([1,.95,.9,.7,.8]))['status'],'bounded_minimum')
        self.assertEqual(profile_identifiability(tbl([.8,.7,.9,.70001,.8]))['status'],'ambiguous_minimum')
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
        self.base=ParametricCAD('import cadquery as cq\ndepth=3.0\nresult=cq.Workplane("XY").box(30,24,10).faces(">Z").workplane().hole(10,depth)')
        self.target=ParametricCAD(self.base.source.replace('depth=3.0','depth=7.0'))
    def frame(self):
        items=[pinhole_fixture(self.target.initial,self.p,[8,6,80],index=0),pinhole_fixture(self.target.initial,self.p,[8,6,-80],index=1,depth_source='metric')]
        F=EvidenceFrame(self.base.initial,[View(v) for v in items],[.5,.5],[[0],[1]],np.eye(3))
        j=[x[0] for x in self.base.fields].index('depth');q=self.base.q.copy();q[j]+=.10
        t=mesh(self.base.build(q));q[j]-=.20;d=(F.vector(t,F.R)-F.vector(mesh(self.base.build(q)),F.R))/.20
        return F,j,d
    def test_metric_single_view_authority(self):
        F,j,d=self.frame()
        _,_,s,_,_,r=F.authorize(d[:,None],np.empty((len(d),0)))
        self.assertEqual(len(s),0,r)
        _,_,s,_,_,r=F.authorize(d[:,None],np.empty((len(d),0)),allow_single_depth=True)
        self.assertGreater(len(s),0,r)
        self.assertEqual(r['modes'][0]['authority'],'metric_depth_single')
    def test_finite_conditional_profile_moves_visible_blind_depth(self):
        F,j,d=self.frame();J,U,s,V,r,info=F.authorize(d[:,None],np.empty((len(d),0)),allow_single_depth=True)
        a=F.parameter_attribution(d);orig=self.base.q.copy()
        best,rep=profile_coordinate(self.base,orig,np.eye(3),F,[j],J,V,[a],time.monotonic()+45,trusted=True,pose_ambiguous=False)
        self.assertIsNotNone(best,rep);self.assertGreater(best['q'][j],0)
        self.assertLess(best['scores'][0],F.scores[0])
        self.assertEqual(self.base.sig,ParametricCAD(self.base.code(best['q'])).sig)
if __name__=='__main__':unittest.main()
