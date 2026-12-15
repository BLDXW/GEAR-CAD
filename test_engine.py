import unittest,tempfile,shutil
from engine import *
class Integration(unittest.TestCase):
    def test_cached(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)
            from generate_samples import generate
            generate()
            src=out/'fit';shutil.copytree('samples/plate',src)
            cfg=json.loads((src/'scene.json').read_text())
            fit=cfg['views'][:2]
            cfg['alignment']=dict(scale=1,Q=np.eye(3).tolist(),offset=[0,0,0])
            (src/'project.json').write_text(json.dumps(cfg))
            np.savez(out/'c.npz',names=[v['image'] for v in fit],K_original=[v['K'] for v in fit],
                    R=[v['R'] for v in fit],t=[v['t'] for v in fit])
            self.assertEqual(connect(src,out,out/'c.npz',None)['status'],'accept')
            self.assertTrue((out/'cad/candidate.step').exists())
