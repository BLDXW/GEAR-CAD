from dataclasses import replace
import unittest
import numpy as np
from ba_demo import scene
from ba import refine,poses
import gei
from plate import initial,fixture,example
from eac import Ledger,solve
from quality import attach,consistency
from routing import shortlist

class TestBA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b=refine(*scene(),sigma=.15)
    def test_gauge(self):
        b=self.b
        np.testing.assert_allclose(b['R'][0],b['R0'][0])
        self.assertTrue(np.all(b['after_px']<b['before_px']))
        self.assertAlmostEqual(np.linalg.norm(b['t'][1]),np.linalg.norm(b['t0'][1]))
    def test_degenerate(self):
        K,R,t,x=scene()
        with self.assertRaises(ValueError): refine(K,R,t*0,x)
    def test_projection(self):
        h=fixture()
        opt=dict(tol=1e-7,gain=.001,radius=1.,noise=.01)
        j=np.ones((4,1))
        self.assertEqual(gei.diagnose(h.fit_rows,j[:,0],j,j,**opt)[0],'check_camera_or_scale')
        self.assertEqual(gei.diagnose(h.fit_rows,j[:,0],j,j,prior=2,**opt)[0],'numeric')
    def test_routing(self):
        values=dict(a=[0.],b=[1.])
        self.assertEqual(shortlist(values,[.01],np.ones(1),2,0,dict(a=[[1]],b=[[1]]))[0],['a','b'])
    def test_confidence(self):
        h=fixture()
        eps={a.key:.1 for a in h.fit_rows}
        with self.assertRaises(ValueError): attach(h,{'fit0':.25},eps)
        h.direct_keys-={'fit0'}
        attach(h,{'fit0':.25},eps)
        self.assertEqual(h.uncertainty['fit0'],.2)
        self.assertEqual(h.fit_rows[0].weight,.25)
    def test_occlusion(self):
        d=np.ones((2,2,2)); k=np.tile(np.eye(3),(2,1,1))
        args=(d,d>0,k,k,np.zeros((2,3)))
        self.assertEqual(consistency(0,0,0,*args),1)
        d[1]*=.5
        self.assertEqual(consistency(0,0,0,*args),.5)
    def test_solve(self):
        host=fixture()
        host.camera_state=self.b
        host.camera_prior=1.
        def camera(p,R,t):
            y,s,_=host.fit(p)
            return np.array(y)+(t[1,0]-self.b['t'][1,0]),s
        host.fit_camera=camera
        db=Ledger(':memory:',initial)
        self.addCleanup(db.db.close)
        self.assertEqual(solve(db,host,'A',replace(example,renders=1000))[1][1].op,'through')
