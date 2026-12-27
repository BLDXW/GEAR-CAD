import unittest,tempfile,json
from pathlib import Path
from craft091 import convert,fixture
from gear10 import finish,save,build,mesh,render,png
from solid09 import camera

class CraftCases(unittest.TestCase):
    def test_union_translation(self):
        p=fixture()
        ops=p['geometry']['operations']
        ops.insert(0,dict(id='moved',type='translate',target='hole',params=dict(vector=[0,0,.4])))
        ops[-1].update(type='union',**{'with':'moved'})
        self.assertGreater(build(convert(p)).Volume(),7200)

    def test_refuse_rotation(self):
        p=fixture()
        p['geometry']['base_shapes'][0]['rotation']=[1,0,0]
        with self.assertRaises(ValueError):convert(p)

    def test_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            initial=convert(fixture())
            views=[]
            for i,eye in enumerate([[50,-30,90],[-10,42,90],[26,55,82]]):
                v=camera(eye,[20,15,3])
                model=convert(fixture())
                if i!=2:model[1]['p']['r']=4.
                im=render(mesh(build(model)),v)
                v.update(image=f'{i}.png',mask=f'm{i}.png',group=i,split='audit' if i==2 else 'fit')
                (d/v['image']).write_bytes(png(im))
                (d/v['mask']).write_bytes(png((im>0).astype('uint8')*255))
                views.append(v)
            save(d/'scene.json',dict(views=views,initial=initial,steps={'hole.r':1}))
            report=finish(d/'scene.json',d,object())
            self.assertEqual(report['status'],'rollback')
            self.assertEqual((d/'gear/result.step').read_bytes(),(d/'gear/initial.step').read_bytes())
