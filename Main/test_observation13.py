"""Integrated mathematical checks; structural AI requests use mocks only."""
import unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from direct12 import ParametricCAD,View,ortho,normalized,mesh,refine,gate
from observation13 import EvidenceFrame,scores
from structural13 import propose_edit,patch_source,localized_edit

def fixtures(shape,path,fronts,with_audit=False):
    out=[]
    for i,front in enumerate(fronts):
        v=dict(size=(96,96),front=front,projection='orthographic',parallel_scale=.55,split='audit' if with_audit and i==len(fronts)-1 else 'fit')
        im=ortho(normalized(mesh(shape)),v);a=path/f'i{i}.png';b=path/f'm{i}.png';Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b);v.update(image=str(a),mask=str(b));out.append(v)
    return out

class Unified(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.path=Path(self.tmp.name)
        self.base=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(30,24,6)')
        self.target=ParametricCAD(self.base.source+'.faces(">Z").workplane().hole(12)')
        self.views=fixtures(self.target.initial,self.path,[(1,1,1),(-1,1,1),(.3,-1,1),(-1,-1,1)],True)
        self.frame=EvidenceFrame(self.base.initial,[View(v) for v in self.views[:3]],[1/3]*3,[[0],[1],[2]],np.eye(3))
    def test_shared_rows_and_nuisance(self):
        F=self.frame;r=F.residual
        self.assertTrue(np.allclose(r,F.vector(F.tris,F.R)))
        self.assertTrue(np.allclose(F.scores,scores(F.views,F.tris,F.R)))
        # Linear nuisance column consumes the same weighted residual.
        rr=r.copy();rr/=np.linalg.norm(rr)
        a=rr.copy();b=np.zeros_like(rr);b[F.row_group==0]=.1
        J=np.column_stack([a,b]);_,U,s,V,rp,info=F.authorize(J,a[:,None])
        self.assertAlmostEqual(float(a@rp),0.,places=8)
        self.assertEqual(info['nuisance_rank'],1)
    def test_single_view_mode_denied(self):
        F=self.frame
        j=np.zeros(len(F.raw));j[F.row_group==0]=.1
        _,_,s,_,_,info=F.authorize(j[:,None],np.empty((len(j),0)))
        self.assertEqual(len(s),0);self.assertEqual(info['modes'][0]['groups'],1)
        j[F.row_group==1]=.1
        _,_,s,_,_,info=F.authorize(j[:,None],np.empty((len(j),0)))
        self.assertEqual(len(s),1)
    def test_face_attribution(self):
        F=self.frame;face=F.localization()['localized_faces'][0]['face']
        col=np.zeros(len(F.raw));col[F.face_ids==face]=F.residual[F.face_ids==face]
        result=F.parameter_attribution(col)
        self.assertEqual(result['faces'][0]['face'],face);self.assertGreater(result['local_evidence'],0)
    def test_local_patch_and_route_guard(self):
        F=self.frame
        info=[dict(rank=1,accepted=False,unexplained_fraction=.9)]
        route=F.route(trusted=True,commit_authorized=True,numeric_info=info)
        self.assertTrue(route['eligible'],route)
        self.assertFalse(F.route(trusted=False,commit_authorized=True,numeric_info=info)['eligible'])
        self.assertFalse(F.route(trusted=True,commit_authorized=False,numeric_info=info)['eligible'])
        self.assertFalse(F.route(trusted=True,commit_authorized=True,numeric_info=[dict(rank=1,accepted=False,unexplained_fraction=.02)])['eligible'])
        calls=[]
        def fake(req,images):
            calls.append((req,images))
            self.assertEqual(len(req['views']),3)
            self.assertEqual(len(images),6)
            return dict(op='cut_cylinder',face_id=route['localized_faces'][0]['face'],center=[0,0,0],radius=6,length=8,axis=[0,0,1],reason='local hole')
        p,r=propose_edit(F,self.base,self.base.q,np.eye(3),route,provider=fake)
        self.assertEqual(len(calls),1);self.assertIsNotNone(p,r)
        self.assertGreaterEqual(len(r['evidence']['supported_groups']),2)
        # Final independent audit is a distinct deterministic judge, not shared with proposer.
        a=[View(self.views[-1])]
        self.assertTrue(gate(F.scores,scores(F.views,mesh(p.initial),np.eye(3)),scores(a,F.tris,np.eye(3)),scores(a,mesh(p.initial),np.eye(3))))
    def test_illegal_oversized_edit(self):
        with self.assertRaises(ValueError):
            patch_source(self.base.source,self.base.initial,dict(op='cut_box',face_id=0,center=[0,0,0],size=[100,100,100],reason='too large'))
    def test_full_mock_closed_loop(self):
        calls=[]
        def fake(req,images):
            calls.append(req)
            return dict(op='cut_cylinder',face_id=req['localized_evidence'][0]['face'],center=[0,0,0],radius=6,length=8,axis=[0,0,1],reason='known missing hole')
        q,R,r=refine(self.base,self.views,trusted=True,iterations=3,max_seconds=60,structural_ai=True,structural_provider=fake)
        self.assertEqual(len(calls),1);self.assertEqual(r['additional_api_calls'],0);self.assertEqual(r['mock_proposal_calls'],1)
        self.assertEqual(r['refinement_outcome'],'structural_candidate_committed');self.assertLess(np.mean(r['audit_final']),np.mean(r['audit_before']))
    def test_same_visibility_raster(self):
        from analysis13 import raster_face_ids
        from direct12 import render_evidence
        from solid09 import camera
        v=View(self.views[0]);ids=raster_face_ids(self.base.initial,v,np.eye(3))
        m=v.predict(mesh(self.base.initial),np.eye(3))[0]
        self.assertTrue(np.array_equal(ids>=0,m))
        cam=camera([60,40,70],[0,0,0]);cam.update(size=(384,384),projection='pinhole',split='fit')
        im,_=render_evidence(mesh(self.base.initial),cam)
        a=self.path/'pin.png';b=self.path/'pinmask.png';Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b)
        cam.update(image=str(a),mask=str(b));v=View(cam)
        self.assertTrue(np.array_equal(raster_face_ids(self.base.initial,v,np.eye(3))>=0,v.predict(mesh(self.base.initial),np.eye(3))[0]))
    def test_estimated_camera_cannot_explain_structure_by_default(self):
        F=self.frame
        info=[dict(rank=1,accepted=False,unexplained_fraction=.9,nuisance_rank=4,projected_fraction=.2)]
        self.assertFalse(F.route(trusted=False,commit_authorized=True,numeric_info=info)['eligible'])
        info[0]['projected_fraction']=.9
        self.assertTrue(F.route(trusted=False,commit_authorized=True,numeric_info=info)['eligible'])
    def test_heldout_contradiction_blocks_mock_patch(self):
        # Fit observations indicate a hole while independent audit does not.
        audit=self.views[-1];im=ortho(normalized(mesh(self.base.initial)),audit)
        Image.fromarray(im).convert('RGB').save(audit['image']);Image.fromarray((im>0).astype('uint8')*255).save(audit['mask'])
        calls=[]
        def fake(req,images):
            calls.append(req)
            return dict(op='cut_cylinder',face_id=req['localized_evidence'][0]['face'],center=[0,0,0],radius=6,length=8,axis=[0,0,1],reason='known fixture')
        q,R,r=refine(self.base,self.views,trusted=True,iterations=3,max_seconds=60,structural_ai=True,structural_provider=fake)
        self.assertEqual(len(calls),1);self.assertFalse(r['structural_committed']);self.assertEqual(r['status'],'rollback')
        self.assertTrue(np.array_equal(q,self.base.q))
    def test_direct_generator_uses_fit_geometry_only(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from direct12 import generate
        received=[]
        cfg=SimpleNamespace(key='mock',endpoint='https://example.invalid/v1/chat/completions',timeout=10,model='kimi-disabled-test')
        class MockClient:
            def __init__(self,*args):self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self,**kwargs):
                received.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='import cadquery as cq\nresult = cq.Workplane("XY").box(1,2,3)'))])
        with patch('astra10.config',return_value=cfg),patch('openai.OpenAI',return_value=None),patch('astra10.BoundedClient',MockClient):
            generate(self.views,self.path/'generated.py',geometry_evidence={'center':[0,0,0],'size':1,'world_extent_ratios':[1,.8,.2]})
        items=received[0]['messages'][0]['content']
        self.assertEqual(sum(x['type']=='image_url' for x in items),3)
        self.assertTrue(any('world_extent_ratios' in x.get('text','') and 'front' in x.get('text','') for x in items))
    def test_default_offline_integrated(self):
        q,R,r=refine(self.base,self.views,trusted=True,iterations=2,max_seconds=45)
        self.assertEqual(r['additional_api_calls'],0);self.assertEqual(r['mock_proposal_calls'],0)
        self.assertTrue(any('parameter_attribution' in x for x in r['events'] if x['stage']=='numeric'))
        self.assertIn('localized_faces',r['structural_evidence'])
if __name__=='__main__':unittest.main()
