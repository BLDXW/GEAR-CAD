import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from batch_generation import plan,read_rows,classify
from cadquery_safe import GeometryInterpreter,Unsupported
from direct12 import ParametricCAD,render_evidence
from gear10 import generation_views,verified_scorer
from observation13 import rank_observations,axis_count
from types import SimpleNamespace


class SafePrograms(unittest.TestCase):
    def test_nested_closure_data_and_controls(self):
        src="""import cadquery as cq
n=3
radius=2.
def points(r):
    def pair(i):
        return (i*r,0)
    out=[]
    for j in range(n):
        if 0<=j<n and j in (0,1,2):
            out.append(pair(j))
    out.extend([(0,r)])
    return out
p=points(radius)
result=None
if result is None:
    result=cq.Workplane('XY').moveTo(*p[0]).lineTo(*p[2]).lineTo(*p[3]).close().extrude(2)
"""
        s=GeometryInterpreter().run(src)
        self.assertAlmostEqual(s.Volume(),8)
        self.assertEqual(ParametricCAD(src).replay_certificate['relative_difference'],0)

    def test_filter_is_not_a_callable(self):
        code="""import cadquery as cq
x=cq.Workplane('XY').box(3,4,2)
result=x.edges().filter(lambda e: abs(e.Center().z-1)<1e-6).fillet(.1)
"""
        self.assertTrue(GeometryInterpreter().run(code).isValid())
        for text in ['e.__class__','open("X")','e.exportStep("X")','e.Center().__dict__','(lambda:True)()']:
            with self.subTest(text=text),self.assertRaises(Unsupported):
                GeometryInterpreter().run(code.replace('abs(e.Center().z-1)<1e-6',text))

    def test_untrusted_syntax(self):
        cases=['a=[]\na.append(a)','a=[]\nb=[a]\na.extend([b])','a=[]\na.extend(range(3000))',
               'x=open("x")','x=__import__("os")','x=eval("1")','x=getattr(cq,"exporters")',
               'def f():\n return f()\nf()','while True: pass','import sys','a=(lambda:2)()',
               'a=2**500','x=[]\nx.extend("bad")','a=list(range(40))\nx=max(*a)',
               'for i in range(1001):\n a=1','x=cq.Workplane().rarray(1,1,1000,1000)',
               'x=cq.Workplane().box(1,1,1).val().exportStep("X")',
               'a=[1]\nfor x in a:\n a.append(1)','def x():\n import math\nx()']
        for text in cases:
            with self.subTest(text=text),self.assertRaises(Unsupported):
                GeometryInterpreter().run(text+'\nresult=cq.Workplane().box(1,1,1)')

    def test_scoring_path_not_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'iou.py';p.write_text("raise AssertionError('loaded')",encoding='utf8')
            with self.assertRaises(ValueError):verified_scorer(p)

    def test_graph_list_dependencies(self):
        src="""import cadquery as cq
w=5.
pts=[]
for p in [(0,0),(w,0),(w,3),(0,3)]:
    pts.append(p)
result=cq.Workplane().polyline(pts).close().extrude(2)
"""
        m=ParametricCAD(src)
        self.assertTrue(any('w' in x['parameter_ids'] for x in m.dag if x['operation']=='polyline'))
        q=m.q.copy();q[[x[0] for x in m.fields].index('w')]=.04
        self.assertGreater(m.build(q).Volume(),m.initial.Volume())
        self.assertTrue(m.graph()['replay_certificate']['topology_equal'])


class Evidence(unittest.TestCase):
    def test_nearest_surface(self):
        tri=np.array([[[-.4,-.4,-.2],[.4,-.4,-.2],[0,.4,-.2]],[[-.4,-.4,.2],[.4,-.4,.2],[0,.4,.2]]])
        for d,expected in [(1,10),(-1,20)]:
            view=dict(projection='orthographic',front=(0,0,d),size=(32,32))
            _,ids=render_evidence(tri,view,[10,20])
            self.assertEqual(ids[16,16],expected)

    def test_duplicate_rays(self):
        views=[SimpleNamespace(v=dict(front=x)) for x in [(1,1,1),(-1,-1,-1),(1,-1,1)]]
        self.assertEqual(axis_count(views,[0,1]),1)
        self.assertEqual(axis_count(views,[0,1,2]),2)

    def test_active_information(self):
        H=np.diag([50.,.01])
        c=[dict(id='duplicate',jacobian=[[3,0]]),dict(id='hidden',jacobian=[[0,8]],visibility=[0]),
           dict(id='camera',jacobian=[[0,10]],nuisance=[[1]]),dict(id='new',jacobian=[[0,1]])]
        picked=rank_observations(H,c,limit=3)
        self.assertEqual([x['id'] for x in picked],['new','duplicate'])
        with self.assertRaises(ValueError):rank_observations(H,[dict(c[0],split='audit')])

    def test_split_immutable(self):
        views=[dict(split='fit') for _ in range(3)]+[dict(split='audit')]
        self.assertEqual(sum(v['split']=='fit' for v in generation_views(views)),4)
        self.assertEqual(views[-1]['split'],'audit')
        dense=views+[dict(split='fit')]
        self.assertEqual(generation_views(dense)[3]['split'],'audit')


class Plans(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.p=Path(tmp.name)
        self.src=self.p/'inputs';self.prior=self.p/'old';self.out=self.p/'out'
        body=dict(model='kimi-k3.1-pro',messages=[dict(role='system',content='2x2 composite'),
                  dict(role='user',content=[dict(type='image_url',image_url=dict(url='data:image/png;base64,AA=='))])])
        self.save(self.src,[dict(custom_id=k,body=body,method='POST',url='/v1/chat/completions') for k in ('a','b','c')])
        self.save(self.prior,[self.response('a'),self.response('b'),self.response('c','stop','result=1')])
    def save(self,path,rows):path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def response(self,k,finish='length',content=''):
        return dict(custom_id=k,response=dict(status_code=200,body=dict(choices=[dict(finish_reason=finish,message=dict(content=content))])))
    def submit_plan(self,budget,**kwargs):
        return plan(self.src,self.out,prior=self.prior,structured=True,budget=budget,**kwargs)
    def test_resume_budget_and_filter(self):
        with self.assertRaises(ValueError):self.submit_plan(24000,ids=['c'])
        self.assertEqual(self.submit_plan(11000)['new_requests'],0)
        self.assertEqual(self.submit_plan(12000,ids=['b'])['new_requests'],1)
        f=self.out/'plan-000.jsonl';before=f.read_bytes()
        self.assertEqual(self.submit_plan(12000)['new_requests'],0)
        f.unlink()
        result=self.submit_plan(24000)
        self.assertEqual(f.read_bytes(),before)
        self.assertEqual(result['call_count'],2)
        body=next(iter(read_rows(f).values()))['body']
        self.assertEqual(body['reasoning_effort'],'low')
        self.assertTrue(body['response_format']['json_schema']['strict'])
        self.assertNotIn('thinking',body)
    def test_merge_and_retry(self):
        a,b=self.submit_plan(24000)['attempts']
        path=self.p/'data';self.save(path,[self.response(b),self.response(a,'stop',json.dumps({'code':'result=cq.Workplane().box(1,2,3)'}))])
        result=self.submit_plan(40000,responses=[path])
        self.assertEqual(result['new_requests'],1)
        self.assertEqual(result['attempts'][a]['status'],'syntax_complete')
        self.assertEqual(self.submit_plan(40000,responses=[path])['new_requests'],0)
        self.assertEqual((self.out/(a+'.cadquery.txt')).read_text(),'result=cq.Workplane().box(1,2,3)')
        self.save(path,[self.response(a)])
        with self.assertRaises(ValueError):self.submit_plan(40000,responses=[path])
    def test_fail_closed(self):
        self.assertEqual(classify(self.response('a','stop','{}'),True)[0],'format')
        self.assertEqual(classify(self.response('a','length','result=1'))[0],'truncated')
        self.assertEqual(classify({'error':{'code':'busy'}})[0],'transport_review')
        self.submit_plan(24000)
        with self.assertRaises(ValueError):self.submit_plan(12000)
        with self.assertRaises(ValueError):plan(self.src,self.out,prior=self.prior,budget=24000)
        self.save(self.prior,[self.response('a'),self.response('a')])
        with self.assertRaises(ValueError):self.submit_plan(24000)


class ProfileAndViewDesign(unittest.TestCase):
    def test_literal_polyline_preserves_shared_edge(self):
        m=ParametricCAD('import cadquery as cq\np=[(1,0),(4,0),(4,6),(1,6)]\nresult=cq.Workplane("XZ").polyline(p).close().revolve(360,(0,0),(0,1))')
        j=next(i for i,f in enumerate(m.fields) if f[2]==4)
        self.assertEqual(len(m.linked_sites[m.fields[j][1]]),2)
        q=m.q.copy();q[j]=.04
        self.assertGreater(m.build(q).Volume(),m.initial.Volume())

    def test_model_based_view(self):
        from observation13 import recommend_orthographic
        import hashlib
        m=ParametricCAD('import cadquery as cq\nh=2\nresult=cq.Workplane("XY").box(10,5,h)')
        names=[f[0] for f in m.fields]
        info=dict(frame='fit_linearization',host_fields=names,fields=['h'],matrix=[[0.]],ridge=.015,
                  at_parameters=m.q.tolist(),rotation=np.eye(3),source_sha256=hashlib.sha256(m.source.encode()).hexdigest())
        views=[dict(id='top',front=[0,0,1],feasible=True),dict(id='side',front=[0,1,0],feasible=True),
               dict(id='blocked',front=[1,0,0],feasible=False)]
        self.assertEqual(recommend_orthographic(m,info,views,h=.1)[0]['id'],'side')
        with self.assertRaises(ValueError):recommend_orthographic(m,info,[dict(views[0],split='audit')])
