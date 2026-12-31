"""Offline ECHO protocol, routing and end-to-end safety tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from direct12 import ParametricCAD, View, refine, run, mesh
from observation13 import EvidenceFrame
from structural13 import (check_diagnosis, diagnose, evidence_packet, propose_edit,
                          review_messages, silhouette_sections)
from test_observation13 import fixtures


class Echo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.base = ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,6)')
        self.frame_code = self.base.source + '.faces(">Z").workplane().rect(26,20).cutThruAll()'
        self.target = ParametricCAD(self.frame_code)
        self.views = fixtures(self.target.initial, self.path,
            [(1,1,2),(-1,1,2),(.3,-1,2),(-1,-1,2)], True)
        self.F = EvidenceFrame(self.base.initial,[View(v) for v in self.views[:3]],
                               [1/3]*3,[[0],[1],[2]],np.eye(3))
        self.args = dict(trusted=True, authorized=True, ambiguous=False,
                         passes=[dict(rank=3,unexplained_fraction=.99)]*2,
                         profiles=[],convergence='stalled',covered=True,stalled=2,enabled=True)
        self.route = diagnose(self.F, **self.args)

    def response(self,req,images):
        return dict(op='rebuild', source=self.frame_code, coordinates='world',
                    diagnosis=dict(photo_structure='frame',prior_error='solid plate',
                        correction='rectangular through cut',uncertainty='wall thickness',
                        evidence_ids=[v['discrepancies'][0]['id'] for v in req['views']]))

    def packet(self):
        return evidence_packet(self.F,self.base,self.base.q,np.eye(3),self.route)

    def test_routing_requires_exhaustion_and_authority(self):
        self.assertEqual(self.route['mode'],'rebuild')
        for change in [dict(enabled=False),dict(authorized=False),dict(ambiguous=True),
                       dict(convergence='insufficient_probe_budget'),dict(covered=False),
                       dict(stalled=1),dict(passes=[dict(rank=0,unexplained_fraction=.99)]*2),
                       dict(passes=[dict(rank=1,accepted=True,unexplained_fraction=.99)]*2)]:
            with self.subTest(change=change):
                self.assertFalse(diagnose(self.F,**{**self.args,**change})['eligible'])

    def test_observation_first_no_audit_or_prior(self):
        req,images=self.packet()
        messages=review_messages(req,images)
        self.assertEqual([len(m['content']) for m in messages],[4,4])
        first=json.loads(messages[0]['content'][0]['text'])
        self.assertEqual(set(first),{'task','observations'})
        self.assertEqual([x['index'] for x in first['observations']['views']],[0,1,2])
        self.assertEqual(first['observations']['hull']['fit_count'],3)
        self.assertTrue(first['observations']['views'][0]['enclosed_background'])
        self.assertNotIn('audit',json.dumps(req))
        self.assertNotIn('iou',json.dumps(req).lower().replace('previous',''))
        self.F.views[0].v['split']='audit'
        with self.assertRaises(ValueError):self.packet()

    def test_sections_need_distinct_axes(self):
        a,b,c=self.F.views
        self.assertIsNone(silhouette_sections([a,b,a]))
        hull=silhouette_sections([a,b,c])
        self.assertEqual(set(hull['sections']),set('XYZ'))

    def test_evidence_ids_checked(self):
        req,imgs=self.packet()
        reply=self.response(req,imgs)
        ids=reply['diagnosis']['evidence_ids']
        for invalid in ([ids[0]]*2,[ids[0],'made_up'],[],None):
            reply['diagnosis']['evidence_ids']=invalid
            with self.assertRaises(ValueError):check_diagnosis(reply,req,self.F)

    def test_single_pixel_boundary_is_not_a_missing_feature(self):
        from structural13 import resolved_local
        v=self.F.views[0]
        o=dict(self.F.observations[0])
        o['observed_inner']=np.zeros_like(v.mask)
        o['observed']=np.roll(o['mask'],1,axis=1)
        self.assertFalse(resolved_local(v,o))
        o['observed']=o['mask'].copy()
        o['observed'][42:54,42:54]=False
        self.assertTrue(resolved_local(v,o))

    def test_cited_regions_must_actually_improve(self):
        from structural13 import verified_repairs
        req,imgs=self.packet()
        diagnosis=self.response(req,imgs)['diagnosis']
        self.assertEqual(verified_repairs(self.F,self.F.tris,np.eye(3),diagnosis),0)
        self.assertEqual(verified_repairs(self.F,mesh(self.target.initial),np.eye(3),diagnosis),3)

    def test_review_preview_is_report_only(self):
        from echo_preview import review_preview
        route=dict(after_pose=.25,fit_loss=.07,continuous_convergence='stalled',
                   unidentifiable_local_parameters=['width'])
        a=review_preview(route,pose_checked=True,numeric_checked=True,ambiguous=False)
        self.assertTrue(a['report_only'])
        self.assertFalse(a['A_after_pose']['flagged'])
        self.assertTrue(a['B_after_geometry']['flagged'])
        b=review_preview(route,pose_checked=False,numeric_checked=False,ambiguous=True)
        self.assertIsNone(b['A_after_pose']['flagged'])
        self.assertIsNone(b['B_after_geometry']['flagged'])

    def test_mock_rebuild_full_native(self):
        source=self.path/'initial.py'
        source.write_text(self.base.source)
        out=self.path/'out'
        with patch('correction10.request_json',side_effect=AssertionError('offline')):
            r=run(source,self.views,out,trusted=True,structural_ai=True,structural_provider=self.response)
        self.assertTrue(r.get('structural_committed'),r.get('reason'))
        from gear_api import __version__
        self.assertEqual(r['echo_version'],__version__)
        preview=json.loads((out/'report.json').read_bytes())['review_preview']
        self.assertTrue(preview['B_after_geometry']['flagged'])
        self.assertGreater(preview['B_after_geometry']['fit_loss'],np.mean(r['fit_final']))
        self.assertEqual((r['additional_api_calls'],r['mock_proposal_calls']),(0,1))
        self.assertEqual(len(list((out/'echo').glob('*.png'))),6)
        self.assertTrue((out/'echo/request.json').exists())
        model=ParametricCAD((out/'refined.py').read_text())
        self.assertAlmostEqual(model.initial.Volume(),self.target.initial.Volume())
        self.assertLess(max(r['audit_final']),1e-6)

    def test_invalid_or_absent_answer_keeps_initial(self):
        for op in ('none','invalid','unsafe'):
            def fake(req,imgs):
                if op=='none':return dict(op='none')
                if op=='invalid':return dict(op='rebuild',source=self.frame_code)
                return dict(self.response(req,imgs), source='import os\nos.remove("no")')
            q,R,r=refine(self.base,self.views,trusted=True,iterations=2,
                         structural_ai=True,structural_provider=fake)
            self.assertEqual(r['status'],'rollback')
            self.assertEqual(r['mock_proposal_calls'],1)
            self.assertFalse(r['structural_committed'])
            np.testing.assert_array_equal(q,self.base.q)

    def test_cached_json_same_checks_no_provider(self):
        req,imgs=self.packet()
        never=lambda *_:self.fail('cached replay cannot request AI')
        fn=lambda x:propose_edit(self.F,self.base,self.base.q,np.eye(3),self.route,never,cached=json.dumps(x))
        self.assertIsNotNone(fn(self.response(req,imgs))[0])
        with self.assertRaises(ValueError):fn(dict(op='rebuild',source=self.frame_code))

    def test_rebuild_audit_veto(self):
        audit=fixtures(self.base.initial,self.path,[(1,1,2),(-1,1,2),(.3,-1,2),(-1,-1,2)],True)[-1]
        # Regenerate fit images only, leaving the contradictory audit intact.
        fit=fixtures(self.target.initial,self.path,[(1,1,2),(-1,1,2),(.3,-1,2)])
        _,_,r=refine(self.base,fit+[audit],trusted=True,iterations=2,
                     structural_ai=True,structural_provider=self.response)
        self.assertTrue(next(e for e in r['events'] if e['stage']=='echo')['fit_selected'])
        self.assertFalse(r['structural_committed'])
        self.assertNotIn('selected_source',r)
        self.assertEqual(r['status'],'rollback')

if __name__=='__main__':
    unittest.main()
