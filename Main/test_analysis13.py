"""Mathematical and interface checks only. No benchmark GT, APIs, or GPU."""
import unittest,tempfile,json
from pathlib import Path
import numpy as np
import cadquery as cq
from PIL import Image
from analysis13 import infer_exact,admit,certified_equal,analyze,FixedBRep,legacy_plan_source
from direct12 import run,normalized,ortho,ParametricCAD
from solid09 import mesh
from craft091 import fixture,convert

def fixture_views(shape,path,audit=True):
    views=[]
    for i,front in enumerate([(1,1,1),(-1,1,1),(1,-1,-1),(-1,-1,1)][:4 if audit else 3]):
        v=dict(size=(96,96),front=front,projection='orthographic',parallel_scale=.55,split='audit' if i==3 else 'fit')
        im=ortho(normalized(mesh(shape)),v);a=path/f'i{i}.png';b=path/f'm{i}.png'
        Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b)
        v.update(image=str(a),mask=str(b));views.append(v)
    return views

class Analysis13Tests(unittest.TestCase):
    def test_inverse_exact(self):
        for sh in [cq.Workplane('XY').box(30,40,10).val(),
                   cq.Workplane('XY').circle(20).circle(10).extrude(4).val(),
                   cq.Workplane('XY').box(30,40,10).faces('>Z').workplane().hole(6,4).val(),
                   cq.Workplane('XY').box(30,40,10).faces('>Z').workplane().rect(6,12).cutThruAll().val(),
                   cq.Workplane('XY').box(30,40,10).faces('>Z').workplane().rect(6,12).cutBlind(-4).val(),
                   cq.Workplane('XY').circle(10).extrude(5).faces('>Z').workplane().circle(6).extrude(10).val()]:
            with self.subTest(volume=sh.Volume()):
                m,r=infer_exact(sh);self.assertIsNotNone(m,r);self.assertTrue(certified_equal(sh,m.initial));self.assertGreater(len(m.fields),0)
    def test_complex_step_always_analysed(self):
        sh=cq.Solid.makeTorus(20,5)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);step=p/'initial.step';cq.exporters.export(sh,str(step))
            model,r=admit(step=step);self.assertIsInstance(model,FixedBRep)
            views=fixture_views(sh,p,audit=False)
            r=run(None,views,p/'out',initial_step=step,trusted=True)
            self.assertTrue(r['analysis_entered']);self.assertTrue(r['analysis_complete']);self.assertFalse(r['numeric_committed'])
            self.assertEqual((p/'out/initial.step').read_bytes(),(p/'out/result.step').read_bytes())
    def test_face_evidence(self):
        sh=cq.Workplane('XY').box(20,30,8).val();target=cq.Workplane('XY').box(20,30,13).val()
        with tempfile.TemporaryDirectory() as d:
            views=fixture_views(target,Path(d))
            r=analyze(sh,views);self.assertEqual(r['valid_views'],3)
            self.assertTrue(any(f['evidence']['visible_views']>0 for f in r['geometry']['faces']))
            self.assertTrue(any(v['missing']+v['false_positive']>0 for v in r['views']))
            self.assertTrue(all(sum(x['nearby_missing'] for x in v['face_evidence'])+v['unassigned_missing']==v['missing'] for v in r['views']))
    def test_bad_source_step_fallback_and_analysis_only(self):
        sh=cq.Workplane('XY').box(40,20,6).val()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);step=p/'initial.step';cq.exporters.export(sh,str(step));code=p/'bad.py';code.write_text('import unsupported_module')
            views=fixture_views(sh,p)
            r=run(code,views,p/'out',initial_step=step,trusted=True,analysis_only=True)
            self.assertEqual(r['parameterization']['status'],'exact_reparameterized');self.assertTrue(r['analysis_entered'])
            self.assertFalse(r['numeric_solver_called'])
    def test_zero_coordinate_free(self):
        code='import cadquery as cq\nx=0\nresult=cq.Workplane("XY").box(30,40,10).faces(">Z").workplane().pushPoints([(x,0)]).hole(8)'
        m=ParametricCAD(code);ids=[x[0] for x in m.fields];self.assertIn('x',ids)
        q=m.q.copy();q[ids.index('x')]=.15
        self.assertGreater(m.initial.cut(m.build(q)).Volume(),0)
    def test_helper_argument_discovery(self):
        m=ParametricCAD('import cadquery as cq\ndef stock(w):\n    return cq.Workplane("XY").box(w,25,10)\nresult=stock(40)')
        self.assertTrue(any(n.startswith('stock:') for n,*_ in m.fields))
    def test_coupled_slot_legacy(self):
        plan=[dict(id='plate',op='box',p=dict(w=40,l=30,h=10,x=0,y=0,z=-5)),
              dict(id='slot_core',op='cut_box',p=dict(w=16,l=6,h=12,x=0,y=0,z=-6)),
              dict(id='a',op='cut_cylinder',p=dict(r=3,h=12,x=-8,y=0,z=-6)),
              dict(id='b',op='cut_cylinder',p=dict(r=3,h=12,x=8,y=0,z=-6))]
        code,mapping,shape=legacy_plan_source(plan);m=ParametricCAD(code)
        self.assertEqual(mapping['a.r'],mapping['slot_core.l']);self.assertEqual(mapping['b.r'],mapping['slot_core.l'])
        q=m.q.copy();q[[x[0] for x in m.fields].index(mapping['slot_core.l'])]=.05
        self.assertTrue(m.build(q).isValid());self.assertLess(m.build(q).Volume(),shape.Volume())
    def test_numeric_analysis_without_audit_never_commits(self):
        code='import cadquery as cq\nwidth=40\nheight=7\nresult=cq.Workplane("XY").box(width,25,height).faces(">Z").workplane().hole(5)'
        goal=ParametricCAD(code.replace('height=7','height=10'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=p/'source.py';source.write_text(code);views=fixture_views(goal.initial,p,audit=False)
            r=run(source,views,p/'out',trusted=True)
            self.assertTrue(r['analysis_complete']);self.assertTrue(r['numeric_solver_called'])
            self.assertFalse(r['commit_authorized']);self.assertFalse(r['numeric_committed'])
            self.assertEqual((p/'out/result.step').read_bytes(),(p/'out/initial.step').read_bytes())
    def test_legacy_equivalence(self):
        code,fields,shape=legacy_plan_source(convert(fixture()));m=ParametricCAD(code)
        self.assertTrue(certified_equal(shape,m.initial));self.assertIn(fields['hole.r'],[x[0] for x in m.fields])

if __name__=='__main__':unittest.main()
