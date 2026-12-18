import unittest,tempfile,json
import numpy as np
import cv2
from pathlib import Path
from image_io import read_image
from photo import demo,run
from rim import first,detect
from cad_demo import initial

class Rays(unittest.TestCase):
    def test_floor(self):
        self.assertEqual(first(initial,[10,15,20],[0,0,-1]),(16.,'A','floor'))
    def test_exit(self):
        self.assertIsNone(first(initial,[30,15,20],[0,0,-1]))
    def test_wall(self):
        self.assertEqual(first(initial,[10,15,9],[1,0,-1]),(3.,'A','wall'))
    def test_back(self):
        self.assertEqual(first(initial,[10,15,-4],[0,0,1])[2],'surface')

class Images(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.tmp.name)/'scene'
        cls.result=demo(cls.root)
        cls.data=json.loads((cls.root/'scene.json').read_text())
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_step(self):
        self.assertEqual(self.result['status'],'accept')
        self.assertAlmostEqual(self.result['radius'],3.4,delta=.04)
        self.assertEqual(self.result['hole_type_evidence'],'unknown')
        self.assertTrue((self.root/'result'/'candidate.step').exists())
    def test_mask_and_textureless(self):
        v=self.data['views'][0]
        cam=[np.array(v[k]) for k in ['K','R','t']]
        im=read_image(str(self.root/'0.png'),0)
        self.assertIsNone(detect(initial,'A',im,*cam,mask=np.zeros_like(im)))
        self.assertIsNone(detect(initial,'A',np.ones_like(im),*cam))
        self.assertIsNone(detect(initial,'A',np.roll(im,4,axis=1),*cam))
    def test_no_permission(self):
        f=self.root/'untrusted.json'
        f.write_text(json.dumps(dict(self.data,trusted_calibration=False)))
        self.assertEqual(run(f,self.root/'untrusted')['status'],'unknown')
    def test_duplicate(self):
        f=self.root/'duplicate.json'
        f.write_text(json.dumps(dict(self.data,views=self.data['views']*2)))
        self.assertEqual(run(f,self.root/'duplicate')['status'],'unknown')
    def test_no_audit(self):
        f=self.root/'short.json'
        f.write_text(json.dumps(dict(self.data,views=self.data['views'][:2])))
        self.assertEqual(run(f,self.root/'short')['status'],'unknown')

class Theory(unittest.TestCase):
    def test_limit(self):
        from rim import open_fraction
        self.assertEqual(open_fraction(3,8,0),1.)
        self.assertEqual(open_fraction(3,8,np.pi/4),0.)
    def test_similarity(self):
        from rim import camera_in_cad
        R,t=camera_in_cad(np.eye(3),np.array([1,2,3]),dict(scale=.5,offset=[1,0,0]))
        np.testing.assert_allclose(t,[4,4,6])
