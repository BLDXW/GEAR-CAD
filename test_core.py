import unittest
from run import *
def ambiguous():
    roi,fit,audit=case('B')
    y,x=np.indices((300,400))/10
    for v in fit+audit:
        v.depth[:]=v.depth%0.01
        v.depth[np.hypot(x-27,y-15)<=1.5]+=4
        if v in fit: v.depth[np.hypot(x-33,y-15)<=1.5]+=12
    return roi,fit,audit
def fake(q,images,limit):
    ids=[next(m['id'] for m in v['markers'] if m['op']=='blind') for v in q['views']]
    return dict(revision=q['revision'],feature=q['feature'],ids=ids,op='blind'),42

class Tests(unittest.TestCase):
    def setUp(self):
        self.db=Versions(':memory:',stock)
        self.addCleanup(self.db.db.close)
    def test_direct(self):
        self.assertEqual(process(self.db,'A',*case('A'),provider=fake)['calls'],0)
        self.assertEqual(self.db.snapshot()[2]['holes']['A']['exit'],1)
    def test_partial(self):
        process(self.db,'A',*case('A'))
        old=self.db.snapshot()[1]
        self.assertEqual(process(self.db,'B',*case('B',True))['status'],'rollback:geometry')
        self.assertEqual(self.db.snapshot()[1],old)
        self.assertEqual(process(self.db,'B',*case('B'))['status'],'accepted')
        self.assertAlmostEqual(self.db.snapshot()[2]['holes']['B']['depth'],4,delta=.02)
    def test_spent(self):
        process(self.db,'B',*case('B',True))
        self.assertEqual(process(self.db,'B',*case('B',True))['status'],'defer:spent')
    def test_hidden(self):
        a=case('A');a[1][0].depth[150,100]=np.nan
        self.assertEqual(process(self.db,'A',*a)['status'],'defer:missing')
    def test_duplicate(self):
        roi,f,a=case('A')
        self.assertEqual(process(self.db,'A',roi,f,[f[0]])['status'],'defer:split')
    def test_abstain(self):
        self.assertEqual(process(self.db,'B',*ambiguous())['status'],'defer:ambiguous')
    def test_valid(self):
        r=process(self.db,'B',*ambiguous(),provider=fake)
        self.assertEqual(r['status'],'accepted')
        self.assertEqual(r['tokens'],42)
    def reject(self,changes):
        def call(*args):
            a,n=fake(*args);a.update(changes);return a,n
        self.assertEqual(process(self.db,'B',*ambiguous(),provider=call)['status'],'reject:proposal')
        self.assertEqual(self.db.current(),stock)
    def test_scope(self): self.reject(dict(radius=5))
    def test_forged(self): self.reject(dict(ids=['x','y']))
    def test_type(self): self.reject(dict(op='through'))
    def test_stale(self): self.reject(dict(revision='old'))
