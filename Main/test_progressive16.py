"""Offline invariants for 1.6.0. Synthetic geometry, no API or benchmark labels."""
from pathlib import Path
import importlib.util
import tempfile
import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from test_observation13 import fixtures
import direct12 as d
import observation13 as ob

class Progressive(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.m=d.ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,22,8)')
        self.t=d.mesh(self.m.initial)
        self.I=np.eye(3)

    def views(self,fronts):
        return [d.View(x) for x in fixtures(self.m.initial,self.root,fronts)]

    def test_vector_raster_matches_frozen_scalar(self):
        path=Path(__file__).resolve().parents[1]/'baseline150/direct12.py'
        spec=importlib.util.spec_from_file_location('frozen_scalar',path)
        old=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        rng=np.random.default_rng(160)
        t=rng.uniform(-.55,.55,(350,3,3))
        t[0]=0
        t[-1]=t[2]
        faces=np.arange(len(t)).tolist()
        for view in [dict(projection='orthographic',front=[1,-2,1],size=(83,109)),
                     dict(R=self.I,t=[0,0,1],K=[[92,0,54],[0,93,42],[0,0,1]],size=(83,109))]:
            for x,y in zip(d.render_evidence(t,view,faces,True),old.render_evidence(t,view,faces,True)):
                np.testing.assert_array_equal(x,y)

    def test_opposite_mask_has_one_vote(self):
        vs=self.views([(1,1,1),(-1,-1,-1)])
        frame=ob.EvidenceFrame(self.m.initial,vs,[.5,.5],[[0],[1]],self.I)
        x=np.zeros(len(frame.residual))
        for sl in frame.slices:x[sl.start]=1
        N=np.empty((len(x),0))
        self.assertEqual(frame.authorize(x[:,None],N)[-1]['rank'],0)
        for sl,v in zip(frame.slices,vs):x[sl.start+v.mask.size]=1
        self.assertEqual(frame.authorize(x[:,None],N)[-1]['rank'],1)

    def test_duplicate_invariance_and_zoom(self):
        vs=self.views([(1,1,1),(1,-1,1)])
        A=ob.EvidenceFrame(self.m.initial,vs,[.5,.5],[[0],[1]],self.I)
        B=ob.EvidenceFrame(self.m.initial,vs+[vs[0]],[.25,.5,.25],[[0,2],[1]],self.I)
        x=A.zoom_column(self.t,self.I)
        y=B.zoom_column(self.t,self.I)
        self.assertGreater(np.linalg.norm(x),0)
        self.assertAlmostEqual(float(x@x),float(y@y),places=6)
        J,_,rank=ob.project_nuisance(x[:,None],ob.BlockNuisance([], [x]))
        self.assertEqual(rank,1)
        self.assertLess(np.linalg.norm(J),1e-6)

    def test_guard_does_not_accept_missing_material(self):
        vs=self.views([(1,1,1),(1,-1,1),(2,3,-4)])
        cut=d.ParametricCAD(self.m.source+'.faces(">Z").workplane().hole(14)')
        b=ob.band_guard(vs[:2],vs[2:],self.t,d.mesh(cut.initial),self.I,shape=cut.initial)
        self.assertFalse(b['allowed'])
        self.assertIn('resolved_contour_loss',b['reasons'])
        self.assertFalse(b['local_certificate'])

    def test_occlusion_not_local(self):
        v=self.views([(0,0,1)])[0]
        s=v.evaluate(self.t,self.I)
        row=v.mask.shape[0]//2
        depth=np.zeros_like(s['depth']);depth[row:]=1.
        add=np.zeros_like(v.mask);add[row]=s['mask'][row]
        v.inner=add
        before=dict(s,depth=depth,inner=np.zeros_like(add))
        change=ob.feature_change(v,before,dict(before,inner=add),[])
        self.assertGreater(change['occlusion'][0],12)
        self.assertEqual(change['responsive_pixels'],0)
        self.assertFalse(change['edge_supported'])

    def test_prefix_winner_survives_new_observation(self):
        vs=self.views([(1,1,1),(1,-1,1),(-1,-1,-1),(1,0,0)])
        def score(views,t,R):
            k=next(i for i,M in enumerate(d.rotations()) if np.array_equal(M,R))
            return np.array({0:[.01,.01,.01,.9],1:[.09,.09,.09,.09]}.get(k,[.8]*4))
        with patch.object(ob,'scores',side_effect=score):
            *_,events=d.solve_pose_hypotheses(self.m,vs,[],[[i] for i in range(4)],
                np.ones(4)/4,self.t,np.array([.8]*4),float('inf'),iterations=0,max_seconds=5)
        self.assertEqual(events[0]['evaluated'],24)
        self.assertEqual(events[0]['anchor_best'],0)
        self.assertEqual({e['index'] for e in events[0]['beam']},{0,1,3})

    def test_audit_does_not_enter_sweep(self):
        items=fixtures(self.m.initial,self.root,[(1,1,1),(-1,1,1),(.3,-1,1)],True)
        _,_,r=d.refine(self.m,items[:-1],trusted=True,iterations=1,max_seconds=5)
        self.assertFalse(r['commit_authorized'])
        self.assertEqual(r['additional_api_calls'],0)
        self.assertEqual(r['status'],'rollback')

