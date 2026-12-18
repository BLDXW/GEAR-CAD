import unittest,tempfile
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
import cadquery as cq
from kernel import build,inspect,artifact,read_step
from cad_demo import initial,demo_host
from history import Versions
from eac import rev,solve
from plate import example

def change(p,i,**kw):
    args=dict(p[i].args)
    args.update(kw)
    return p[:i]+(replace(p[i],args=tuple(args.items())),)+p[i+1:]

class RealCAD(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'v.db'
    def store(self):
        db=Versions(self.path,initial)
        self.addCleanup(db.db.close)
        return db
    def test_analytic(self):
        s,m=build(initial)
        self.assertTrue(s.isValid())
        self.assertEqual(m['holes']['A']['depth'],4)
        self.assertEqual(m['holes']['B']['exit'],1)
    def test_overlap(self):
        self.assertRaises(ValueError,build,change(initial,2,x=13))
    def test_wall(self):
        self.assertRaises(ValueError,build,change(initial,1,x=2))
    def test_blind(self):
        self.assertRaises(ValueError,build,change(initial,1,depth=8))
    def test_disconnected(self):
        s=build(initial)[0]
        self.assertRaises(ValueError,inspect,cq.Compound.makeCompound([s,s.translate((60,0,0))]),initial)
    def test_equal_volume_wrong_location(self):
        other=change(initial,1,x=11)
        self.assertRaises(ValueError,inspect,build(other)[0],initial)
    def test_incorrect_step(self):
        data,_=artifact(initial)
        self.assertRaises(ValueError,read_step,data,change(initial,1,radius=4))
    def test_step_failure(self):
        db=self.store()
        with patch('history.artifact',side_effect=RuntimeError('export failed')):
            self.assertEqual(solve(db,demo_host(),'A',example,audit_id='a')[0],'error')
        self.assertEqual(db.current(),initial)
        self.assertEqual(db.latest()[0],1)
    def test_sql_failure(self):
        db=self.store()
        with patch.object(db,'save',side_effect=RuntimeError):
            self.assertRaises(RuntimeError,db.commit,rev(initial),change(initial,1,radius=4))
        self.assertEqual(db.current(),initial)
        self.assertEqual(db.latest()[0],1)
    def test_corrupt(self):
        db=self.store()
        db.db.execute("UPDATE versions SET step=x'0000'")
        self.assertRaises(ValueError,db.restore,1)
    def test_aba(self):
        db=self.store()
        late=self.store()
        self.assertTrue(db.commit(rev(initial),change(initial,1,radius=4)))
        self.assertTrue(db.restore(1))
        self.assertFalse(late.commit(rev(initial),change(initial,1,radius=5)))
        self.assertEqual(db.current(),initial)
    def test_real_run(self):
        db=self.store()
        self.assertEqual(solve(db,demo_host(True),'A',example,audit_id='a')[0],'rollback:surface_iou')
        self.assertEqual(db.latest()[0],1)
        self.assertEqual(solve(db,demo_host(),'A',example,audit_id='b')[0],'accept')
        db=self.store()
        self.assertEqual(db.snapshot()[2]['holes']['A']['exit'],1)
        self.assertTrue(db.restore(1))
        self.assertEqual(db.snapshot()[1],db.snapshot(1)[1])

class Baseline(unittest.TestCase):
    def test_gate(self):
        from gei import Atom
        h=demo_host()
        guess={'plate':dict(width=40.,length=30.,height=8.),'A':dict(radius=4.,x=10.,y=15.,op='through')}
        self.assertIsNone(Versions.from_ai(':memory:',h,guess)[1])
        for name in ['fit','audit']:
            rows=[]
            for owner,fields in guess.items():
                for k,v in fields.items():
                    key=name+owner+k
                    h.obs[key]=('exit',1.,.01) if k=='op' else (k,v,.01)
                    rows.append(Atom(key,name,name,owner,key,'mask',1))
            setattr(h,name+'_rows',rows)
        h.direct_keys=frozenset(h.obs)
        db=Versions.from_ai(':memory:',h,guess)[1]
        self.assertEqual(db.current()[1].op,'through')
        db.db.close()
        h.audit_rows.pop()
        self.assertIsNone(Versions.from_ai(':memory:',h,guess)[1])
