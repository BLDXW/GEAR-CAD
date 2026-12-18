import unittest
from vista import gate
from unittest.mock import patch
from photo import demo
from pathlib import Path
import tempfile

class Verification(unittest.TestCase):
    def test_limits(self):
        def decision(*gains):
            return gate([dict(before=dict(score=0),after=dict(score=g)) for g in gains])
        self.assertFalse(decision(.1,-.006))
        self.assertFalse(decision(.001))
        self.assertFalse(decision(float('nan')))
        self.assertTrue(decision(.02,-.004))
    def test_veto(self):
        with tempfile.TemporaryDirectory() as d, patch('vista.photo_frame',return_value=lambda p:dict(score=.5)):
            root=Path(d)/'scene'
            self.assertEqual(demo(root)['status'],'rollback:vista')
            self.assertFalse((root/'result/candidate.step').exists())
