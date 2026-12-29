import unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from direct12 import ParametricCAD, rotations, observable, gate, ortho, normalized, refine, export
from solid09 import mesh
from cadquery_safe import Unsupported

class Native(unittest.TestCase):
    def test_geometry_replay(self):
        code='''import cadquery as cq
width=40
height=10
diameter=8
result=cq.Workplane("XY").box(width,30,height).faces(">Z").workplane().pushPoints([(-10,0),(10,0)]).hole(diameter)
'''
        m=ParametricCAD(code);n=[x[0] for x in m.fields]
        self.assertIn('width',n);self.assertIn('diameter',n)
        self.assertEqual(m.initial.Volume(),m.build(m.q).Volume())
        q=m.q.copy();q[n.index('diameter')]=.05
        self.assertLess(m.build(q).Volume(),m.initial.Volume())
        self.assertEqual(len(m.graph()['brep']['face_edges']),len(m.initial.Faces()))
    def test_ring_and_blind(self):
        for code in ['result=cq.Workplane("XY").circle(20).circle(10).extrude(3)',
            'result=cq.Workplane("XY").box(30,40,10).faces(">Z").workplane().hole(5,3)',
            'result=cq.Workplane("XY").box(30,40,10).faces(">Z").workplane().rect(5,10).cutBlind(-3)']:
            m=ParametricCAD('import cadquery as cq\n'+code)
            self.assertGreater(len(m.fields),1);self.assertTrue(m.build(m.q).isValid())
    def test_safe_helper(self):
        m=ParametricCAD('import cadquery as cq\ndef stock(w):\n    return cq.Workplane("XY").box(w,25,10)\nresult=stock(40)')
        self.assertAlmostEqual(m.initial.Volume(),10000.)
    def test_native_craft_rotation(self):
        from craft_native12 import to_cadquery
        plan=dict(metadata=dict(version='1.0',units='mm'),parameters={'radius':{'value':2}},geometry=dict(base_shapes=[dict(id='body',type='box',size=[30,30,10],center=True),dict(id='hole',type='cylinder',radius='radius',height=40,center=True)],operations=[dict(id='rot',type='rotate',target='hole',params=dict(axis=[1,0,0],angle=90)),dict(id='cut',type='difference',target='body',with_=['rot'])]),final_output='cut')
        plan['geometry']['operations'][-1]['with']=plan['geometry']['operations'][-1].pop('with_')
        m=ParametricCAD(to_cadquery(plan))
        self.assertAlmostEqual(m.initial.Volume(),9000-30*4*np.pi,places=4)
        plan['geometry']['operations'][0]['type']='minkowski'
        with self.assertRaises(Unsupported):to_cadquery(plan)
    def test_discrete_lock(self):
        m=ParametricCAD('import cadquery as cq\nn=4\nw=4\nresult=cq.Workplane("XY").box(40,40,10).faces(">Z").workplane().rarray(10,10,n,n).hole(w)')
        self.assertNotIn('n',[x[0] for x in m.fields]);self.assertIn('n',m.locked)
    def test_invalid_source(self):
        for code in ['import os\nresult=os.system("echo nope")','import cadquery as cq\nresult=cq.Workplane("XY").box(1,2,3).val().exportStep("/tmp/bad")']:
            with self.assertRaises(Unsupported):ParametricCAD(code)
    def test_observability(self):
        J=np.array([[1.,1.],[0.,1.],[0.,0.]])
        _,_,s,V,_=observable(J,np.array([[1.],[0.],[0.]]))
        self.assertEqual(len(s),1);self.assertAlmostEqual(abs(V[0,1]),1)
    def test_gate(self):
        self.assertTrue(gate(np.array([.2,.3]),np.array([.1,.2]),np.array([.4]),np.array([.3])))
        self.assertFalse(gate(np.array([.2,.3]),np.array([.1,.2]),np.array([.4]),np.array([.5])))
    def test_pose_and_export(self):
        m=ParametricCAD('import cadquery as cq\nresult=cq.Workplane("XY").box(40,20,5).faces(">Z").workplane().hole(8)')
        self.assertEqual(len(list(rotations())),24)
        R=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);items=[]
            for i,front in enumerate([(1,1,1),(-1,1,-1),(1,-1,-1),(-1,-1,1)]):
                v=dict(size=(96,96),front=front,projection='orthographic',parallel_scale=.55,split='audit' if i==3 else 'fit')
                im=ortho(normalized(mesh(m.initial))@R.T,v);a=p/f'i{i}.png';b=p/f'm{i}.png'
                Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b)
                v.update(image=str(a),mask=str(b));items.append(v)
            q,Q,r=refine(m,items,trusted=True,iterations=0)
            self.assertEqual(r['status'],'accept')
            export(m,q,Q,p/'model.step');self.assertTrue((p/'model.step').is_file())
            q,Q,r=refine(m,items,trusted=False,iterations=1)
            self.assertEqual(r['status'],'rollback')
    def test_numeric_shape(self):
        # Known analytic fixture, not a benchmark experiment.
        m=ParametricCAD('import cadquery as cq\nwidth=40\nheight=7\nresult=cq.Workplane("XY").box(width,25,height).faces(">Z").workplane().hole(5)')
        truth=ParametricCAD(m.source.replace('height=7','height=10'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);items=[]
            for i,front in enumerate([(1,1,1),(-1,1,-1),(1,-1,-1),(-1,-1,1)]):
                v=dict(size=(96,96),front=front,projection='orthographic',parallel_scale=.55,split='audit' if i==3 else 'fit')
                im=ortho(normalized(mesh(truth.initial)),v);a=p/f'i{i}.png';b=p/f'm{i}.png'
                Image.fromarray(im).convert('RGB').save(a);Image.fromarray((im>0).astype('uint8')*255).save(b)
                v.update(image=str(a),mask=str(b));items.append(v)
            q,Q,r=refine(m,items,trusted=True,iterations=3)
            self.assertEqual(r['status'],'accept')
            self.assertGreater(q[[x[0] for x in m.fields].index('height')],0.)
            self.assertLess(np.mean(r['fit_final']),np.mean(r['fit_before']))
            self.assertTrue(any(e['stage']=='numeric' and e.get('accepted') for e in r['events']))
if __name__=='__main__':unittest.main()
