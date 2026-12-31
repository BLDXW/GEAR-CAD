"""ECHO 1.1 offline checks, including actual proposal arbitration."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from analysis13 import certified_equal
from direct12 import ParametricCAD, View, mesh, refine, run
from observation13 import EvidenceFrame
from pattern11 import pattern_geometry, program, stable_count, evidence, measure_period
from structural13 import diagnose, early_ready
from test_observation13 import fixtures


class Review(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.base=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,6)')
        self.fronts=[(1,1,2),(-1,1,2),(.3,-1,2),(-1,-1,2)]
        self.target=ParametricCAD(self.base.source+'.faces(">Z").workplane().rect(26,20).cutThruAll()')
        self.items=fixtures(self.target.initial,self.path,self.fronts,True)
        self.frame=EvidenceFrame(self.base.initial,[View(v) for v in self.items[:3]],
            [1/3]*3,[[0],[1],[2]],np.eye(3))
        self.options=dict(trusted=True,authorized=True,ambiguous=False,enabled=True,covered=False,
            passes=[dict(rank=2,unexplained_fraction=.99)]*2,profiles=[],convergence='probe',stalled=2)

    def test_A_requires_all_pose_probes_and_does_not_need_full_graph(self):
        row=dict(complete=True,loss=.51,gain=.003)
        self.assertTrue(early_ready([row,row]))
        for competitor in (dict(row,gain=.2),dict(row,loss=.06),dict(row,complete=False)):
            self.assertFalse(early_ready([row,competitor]))
        route=diagnose(self.frame,**self.options,poses=[row],node='A')
        self.assertTrue(route['eligible'])
        self.assertFalse(diagnose(self.frame,**self.options,node='B')['eligible'])
        for block in (dict(ambiguous=True),dict(enabled=False),dict(authorized=False),
                      dict(convergence='budget_exhausted'),dict(stalled=1)):
            self.assertFalse(diagnose(self.frame,**{**self.options,**block},poses=[row],node='A')['eligible'])

    def test_one_request_across_A_and_B(self):
        calls=[]
        def decline(req,images):
            calls.append(req['node'])
            return {'op':'none'}
        row=dict(complete=True,loss=.52,gain=0.)
        with patch('structural13.pose_summary',return_value=[row]):
            _,_,r=refine(self.base,self.items,iterations=4,trusted=True,
                         structural_ai=True,structural_provider=decline)
        self.assertEqual(calls,['A'])
        self.assertEqual(r['mock_proposal_calls'],1)
        self.assertEqual(r['additional_api_calls'],0)
        self.assertEqual(r['status'],'rollback')

    def test_B_global_rebuild_from_local_hole(self):
        target=ParametricCAD(self.base.source+'.faces(">Z").workplane().hole(12)')
        views=fixtures(target.initial,self.path,[(1,1,1),(-1,1,1),(.3,-1,1),(-1,-1,1)],True)
        calls=[]
        def rebuild(req,images):
            calls.append((req,images))
            ids=[r['discrepancies'][0]['id'] for r in req['views'] if r['discrepancies']]
            return dict(op='rebuild',source=target.source,coordinates='source',
                diagnosis=dict(photo_structure='plate with opening',prior_error='missing opening',
                    correction='rebuild profile and cut hole',uncertainty='wall depth',evidence_ids=ids))
        _,_,r=refine(self.base,views,trusted=True,iterations=3,structural_ai=True,structural_provider=rebuild)
        self.assertEqual(len(calls),1)
        req,images=calls[0]
        self.assertEqual((req['node'],req['mode']),('B','rebuild'))
        self.assertIn('trajectory',req['review_evidence'])
        self.assertIn('crop_xyxy',req['observations']['views'][0])
        self.assertEqual(len(images),6)
        self.assertNotIn('audit',json.dumps(req))
        self.assertTrue(r['structural_committed'],[e for e in r['events'] if e['stage']=='echo'])

    def test_user_editability_overrides_review(self):
        file=self.path/'base.py'
        file.write_text(self.base.source)
        with patch('pattern11.search',side_effect=AssertionError('locked')):
            r=run(file,self.items,self.path/'out',trusted=True,editable_fields=[],
                  structural_ai=True,structural_provider=lambda *_:self.fail('locked'))
        self.assertFalse(r.get('structural_committed'))
        self.assertEqual(r['additional_api_calls'],0)
        self.assertFalse((self.path/'out/echo').exists())

    def test_weak_parameter_does_not_veto_disjoint_discrete_evidence(self):
        frame=self.frame
        frame.scores[:]=.04
        args=dict(self.options,covered=True,convergence='stalled')
        with patch.object(frame,'route',wraps=frame.route) as original:
            data=original(trusted=True,commit_authorized=True,numeric_info=args['passes'])
            data.update(reason='local_parameter_not_identifiable',eligible=False,
                        unidentifiable_local_parameters=['unrelated_dimension'])
            original.side_effect=lambda **kw:data.copy()
            r=diagnose(frame,**args,pattern=dict(status='contradiction',decision='uncertified_parameterization'))
            self.assertTrue(r['eligible'])
            self.assertEqual(r['node'],'B')


class Patterns(unittest.TestCase):
    def test_generic_axis_permutations_and_offsets(self):
        for axes,side in [([1,2,0],-1),([0,2,1],1),([2,0,1],1)]:
            spec=dict(axes=axes,center=[2.,1.,-4.],side=side)
            model=ParametricCAD(program(spec,4,[22.,24.,20.],3,14,1.5))
            p=pattern_geometry(model.initial)
            self.assertEqual(p['axes'],axes)
            self.assertEqual(p['count'],4)
            restored=program(p,4,p['extent'],p['wall'],p['span'],p['thickness'])
            self.assertTrue(certified_equal(model.initial,ParametricCAD(restored).initial))

    def test_group_holdout_blocks_fragile_choice(self):
        scores={4:dict(scores=[0.,0.,.8,.8]),5:dict(scores=[.6,.6,.6,.6])}
        n,left,stable=stable_count(scores,np.array([.25]*4),[[0,1],[2],[3]])
        self.assertEqual(n,4)
        self.assertIn(5,left)
        self.assertFalse(stable)

    def test_opposite_and_duplicate_axes_do_not_multiply_votes(self):
        from types import SimpleNamespace
        views=[SimpleNamespace(v=dict(front=f,split='fit')) for f in ((1,0,0),(-1,0,0),(1,0,0))]
        with patch('pattern11.measure_period',return_value=dict(lines=8,count=6,pitch=.1)) as scan:
            ev=evidence(views,np.eye(3),dict(axes=[0,1,2],count=4),time.monotonic()+10)
        self.assertEqual(scan.call_count,1)
        self.assertEqual(ev['status'],'inconclusive')
        views[0].v['split']='audit'
        with self.assertRaises(ValueError):measure_period(views[0],np.ones(3))

    def test_period_from_multiline_pixels(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bands.png'
            image=np.full((160,160),32,np.uint8)
            for j in range(6):image[20+20*j:23+20*j,15:145]=220
            Image.fromarray(image).save(path)
            v=SimpleNamespace(v=dict(front=(1,0,0),image=str(path),split='fit',parallel_scale=.5))
            d=measure_period(v,np.array([0,0,1]))
            self.assertEqual(d['count'],6)
            self.assertAlmostEqual(d['pitch'],.125,places=3)

