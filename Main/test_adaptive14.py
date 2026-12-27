"""P4-P7 controls; no network or provider calls."""
import unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from cadquery_safe import deterministic_execution_repair,GeometryInterpreter,Unsupported
from analysis13 import admit
from direct12 import ParametricCAD,View,mesh,refine,generate
from observation13 import EvidenceFrame
from test_consolidated13 import pinhole_fixture
from test_observation13 import fixtures

class Adaptive14(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
        self.m=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,10)')
    def test_safe_canonicalization_and_admission(self):
        c='import cadquery as cad\npart=cad.Workplane("XY").box(30,24,10)\nshow_object(part)'
        fixed,info=deterministic_execution_repair(c)
        self.assertTrue(info["valid_solid"])
        self.assertAlmostEqual(GeometryInterpreter().run(fixed).Volume(),self.m.initial.Volume())
        m,r=admit(source=c)
        self.assertIn('execution_repair',r['status'])
        self.assertEqual(m.initial.Volume(),self.m.initial.Volume())
        with self.assertRaises(Exception):deterministic_execution_repair('import os\nimport cadquery as cad\npart=cad.Workplane("XY").box(1,2,3)\nshow_object(part)\nos.system("bad")')
        with self.assertRaises(Unsupported):deterministic_execution_repair('import cadquery as cad\ncad=5\nshow_object(cad)')
        with self.assertRaises(Exception):deterministic_execution_repair('import cadquery as cad\na=cad.Workplane("XY").box(1,2,3)\nb=cad.Workplane("XY").box(4,5,6)')
    def test_depth_cannot_disappear_to_avoid_loss(self):
        item=pinhole_fixture(self.m.initial,self.p,[8,6,80])
        v=View(item);small=ParametricCAD(self.m.source.replace('box(30,24,10)','box(16,14,10)'))
        true=v.evaluate(mesh(self.m.initial),np.eye(3));bad=v.evaluate(mesh(small.initial),np.eye(3))
        absent=(v.depth_conf>0)&true['mask']&~bad['mask']
        self.assertGreater(absent.sum(),12);self.assertTrue(np.all(bad['depth_residual'][absent]>0))
    def test_budget_route_is_not_structure(self):
        t=ParametricCAD(self.m.source+'.faces(">Z").workplane().hole(10)')
        items=fixtures(t.initial,self.p,[(1,1,1),(-1,1,1),(-1,-1,1)])
        F=EvidenceFrame(self.m.initial,[View(x) for x in items],[1/3]*3,[[0],[1],[2]],np.eye(3))
        info=[dict(rank=1,accepted=False,unexplained_fraction=.90)]
        r=F.route(trusted=True,commit_authorized=True,numeric_info=info,convergence='budget_exhausted')
        self.assertFalse(r['eligible']);self.assertEqual(r['reason'],'continuous_budget_exhausted')
    def test_adaptive_budget_reports(self):
        truth=ParametricCAD(self.m.source.replace('box(30,24,10)','box(30,24,14)'))
        items=fixtures(truth.initial,self.p,[(1,1,1),(-1,1,-1),(1,-1,-1),(-1,-1,1)],True)
        q,R,r=refine(self.m,items,trusted=True,max_seconds=35)
        self.assertTrue(r['adaptive_iterations'])
        self.assertIn('convergence_status',r);self.assertIn('commit_safeguards',r)
        self.assertEqual(r['additional_api_calls'],0)
        self.assertTrue(any('trust_radius_next' in e for e in r['events'] if e.get('stage')=='numeric'))
    def test_optional_execution_retry_bounded(self):
        cfg=SimpleNamespace(key='mock',endpoint='https://example.invalid/v1/chat/completions',timeout=10,model='kimi-mock',max_output=1024)
        replies=['import cadquery as cq\nresult=cq.Workplane("XY").invalidmethod()','import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,10)']
        calls=[]
        class Fake:
            def __init__(self,*x): self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.call))
            def call(self,**kw):
                calls.append(kw);return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replies[len(calls)-1]))])
        items=fixtures(self.m.initial,self.p,[(1,1,1),(-1,1,1)],True)
        with patch('astra10.config',return_value=cfg),patch('openai.OpenAI',return_value=None),patch('astra10.BoundedClient',Fake):
            out=generate(items,self.p/'generated.py',execution_repair=True)
        self.assertEqual(len(calls),2)
        self.assertEqual(len(calls[1]['messages']),1)
        self.assertNotIn('image_url',str(calls[1]['messages']))
        self.assertTrue(GeometryInterpreter().run(out.read_text()).isValid())
if __name__=='__main__':unittest.main()
