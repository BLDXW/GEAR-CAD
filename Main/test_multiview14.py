"""Offline regression for the 1.4.1 view policy. No paid API or VGGT weights."""
import json, tempfile, unittest, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image
import gear10 as g
from view_selection import select_views
import direct12

class MultiView(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
    def fixtures(self,n=49):
        views=[]
        for i in range(n):
            a=2*np.pi*i/n
            img=np.full((32,32,3),245,np.uint8);img[5:27,5:27]=[40+i,80,90];img[10:13,10:22]=0
            mask=np.zeros((32,32),np.uint8);mask[5:27,5:27]=255
            ip=self.p/f'{i}.png';mp=self.p/f'm{i}.png'
            Image.fromarray(img).save(ip);Image.fromarray(mask).save(mp)
            views.append(dict(image=str(ip),mask=str(mp),group=str(i),split='audit' if i%7==6 else 'fit',
                projection='orthographic',front=[float(np.cos(a)),float(np.sin(a)),.4 if i%2 else -.4],
                width=32,height=32,size=[32,32],parallel_scale=.8))
        return views
    def test_small_benchmark_unchanged(self):
        v=self.fixtures(4);v[-1]['split']='audit';chosen,info=select_views(v)
        self.assertEqual(chosen,v[:3]);self.assertEqual(info['fit_count'],3)
    def test_direction_and_no_audit_read(self):
        v=self.fixtures()
        for x in v:
            if x['split']=='audit':x.update(image='/must-not-read',mask='/must-not-read')
        a,r=select_views(v)
        self.assertTrue(4<=len(a)<=8);self.assertTrue(all(x['split']=='fit' for x in a))
        self.assertEqual([x['group'] for x in a],[x['group'] for x in select_views(v)[0]])
        self.assertEqual(r['method'],'direction_and_2d_edge_fallback')
        self.assertEqual(r['fit_count'],42)
        self.assertGreater(r['selection_steps'][-1]['fit_direction_coverage'],r['selection_steps'][0]['fit_direction_coverage'])
    def test_voxel_selection_prefers_new_surface(self):
        v=self.fixtures(10)
        # 9 fitting views: redundant observations on left, one unique
        # feature-bearing surface on right. The audit is never sampled.
        base=np.stack([np.linspace(0,1,30),np.zeros(30),np.zeros(30)],axis=1)
        points={str(i):(base+np.array([0,0,0]),np.ones(30),np.ones(30),1.) for i in range(10)}
        points['9']=(base+np.array([0,3,0]),np.ones(30),np.full(30,3.),1.)
        def fake(x):
            self.assertEqual(x['split'],'fit');return points[x['group']]
        with patch('view_selection.samples',fake):
            a,r=select_views(v,maximum=4)
        self.assertEqual(r['method'],'weighted_observed_voxel_and_direction')
        self.assertIn('9',[x['group'] for x in a]);self.assertEqual(len(a),4)
        self.assertAlmostEqual(r['selection_steps'][-1]['observed_geometry_coverage'],1.)
    def test_prepare_49_and_4_split(self):
        v=self.fixtures(49)
        # Move masks away from photo root, as in actual input layout.
        src=self.p/'input';src.mkdir();(src/'masks').mkdir();out=self.p/'out';out.mkdir()
        for i,x in enumerate(v):
            Path(x['image']).rename(src/f'{i:03}.png');Path(x['mask']).rename(src/'masks'/f'{i:03}.png')
        r=g.prepare(src,out)
        self.assertEqual(len(r),49);self.assertEqual(sum(x['split']=='audit' for x in r),6)
        self.assertEqual(sum(x['split']=='fit' for x in r),43)
    def test_chunk_fit_and_audit_gauge(self):
        v=self.fixtures(49);weights=self.p/'model.pt';weights.touch()
        fit={int(x['group']) for x in v if x['split']=='fit'}
        seen=[];K=np.array([[30.,0,15.5],[0,30.,15.5],[0,0,1.]])
        centers=np.array([[float(np.cos(i/49*2*np.pi)),float(np.sin(i/49*2*np.pi)),.1*(i%3)] for i in range(49)])
        def prep(paths):
            ids=np.array([int(x.stem) for x in paths]);return ids,None,np.tile(np.eye(3),(len(ids),1,1))
        def predict(ids,*_):
            ids=list(ids);seen.append(ids)
            s=1. if len(seen)==1 else 2.+len(seen)/10
            b=np.zeros(3) if len(seen)==1 else np.array([.3,-.4,.2])
            local=(centers[ids]-b)/s
            E=np.concatenate([np.tile(np.eye(3)[None],(len(ids),1,1)),-local[:,:,None]],axis=2)
            return np.tile(K,(len(ids),1,1)),E,np.full((len(ids),32,32),4./s),np.ones((len(ids),32,32))
        with patch.object(g.vg,'prepare',prep),patch.object(g.vg,'predict',predict):
            cloud=g.poses(v,weights,self.p,batch_size=16)
        self.assertTrue(np.isfinite(cloud).all());self.assertTrue(all(len(x)<=16 for x in seen))
        fit_calls=[set(x) for x in seen if all(i in fit for i in x)]
        self.assertEqual(set.union(*fit_calls),fit)
        # Audit passes may use fit anchors but never alter stored fit cameras/depth.
        for x in v:
            i=int(x['group']);np.testing.assert_allclose(-np.asarray(x['R']).T@x['t'],centers[i],atol=1e-8)
            if i in fit:
                with np.load(x['depth_npz']) as d:self.assertAlmostEqual(d['depth'][10,10],4)
            else:self.assertNotIn('depth_npz',x)
        check=json.loads((self.p/'camera_check.json').read_text())
        self.assertEqual(check['registered_fit_views'],len(fit));self.assertTrue(any(c['stage']=='audit_registration' for c in check['batches']))
    def test_generator_budget_and_native_entry(self):
        v=self.fixtures(49);scene=self.p/'scene.json'
        scene.write_text(json.dumps(dict(views=v,camera_calibration='trusted')))
        received=[];passed=[]
        cfg=SimpleNamespace(key='mock',endpoint='https://example.invalid/v1/chat/completions',timeout=10,model='mock')
        class Client:
            def __init__(self,*_):self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
            def create(self,**kw):
                received.append(kw)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='import cadquery as cq\nresult=cq.Workplane("XY").box(1,2,3)'))])
        def refine(source,views,out,**kw):
            passed.extend(views);return {'status':'mock'}
        out=self.p/'output'
        with patch.object(g,'ai_config',return_value=cfg),patch('astra10.config',return_value=cfg),patch('openai.OpenAI',return_value=None),patch('astra10.BoundedClient',Client),patch.object(direct12,'run',refine),patch.object(sys,'argv',['gear10.py',str(scene),'--direct','--ai-max-views','6','--out',str(out)]):
            r=g.main()
        self.assertEqual(r['status'],'mock');self.assertEqual(len(passed),49)
        self.assertEqual(len(received),1)
        images=[x for x in received[0]['messages'][0]['content'] if x['type']=='image_url']
        self.assertTrue(4<=len(images)<=6)
        policy=json.loads((out/'view_selection.json').read_text())
        self.assertEqual(len(images),len(policy['selected_groups']))
        self.assertTrue(set(policy['selected_groups'])<={x['group'] for x in v if x['split']=='fit'})
    def test_depth_sample_coordinates(self):
        from view_selection import samples
        v=self.fixtures(1)[0];v.update(projection='pinhole',K=np.eye(3).tolist(),R=np.eye(3).tolist(),t=[0,0,0],depth_scale=2.)
        v['depth_npz']=str(self.p/'depth.npz');np.savez(v['depth_npz'],depth=np.full((32,32),2.),confidence=np.ones((32,32)))
        pts,confidence,importance,quality=samples(v)
        np.testing.assert_allclose(pts[:,2],4.)
        self.assertEqual(quality,1.);self.assertTrue(np.all(importance>=1.))
    def test_block_projection_matches_dense(self):
        from observation13 import BlockNuisance,project_nuisance
        rng=np.random.default_rng(22);J=rng.normal(size=(32,4));r=rng.normal(size=32)
        a=rng.normal(size=(12,3));b=rng.normal(size=(20,2));g=rng.normal(size=(32,2))
        N=np.zeros((32,7));N[:12,:3]=a;N[12:,3:5]=b;N[:,5:]=g
        B=BlockNuisance([(slice(0,12),list(a.T)),(slice(12,32),list(b.T))],list(g.T))
        j1,r1,rank1=project_nuisance(J,N,r);j2,r2,rank2=project_nuisance(J,B,r)
        np.testing.assert_allclose(j1,j2,atol=1e-10);np.testing.assert_allclose(r1,r2,atol=1e-10);self.assertEqual(rank1,rank2)
    def test_dense_authority_and_local_gain(self):
        from observation13 import group_fraction
        self.assertEqual(group_fraction(3),.025)
        self.assertGreater(1/43,group_fraction(43))
        from direct12 import fit_gate
        b=np.full(43,.2);a=b.copy();a[:2]-=.01
        groups=[[i] for i in range(43)]
        self.assertFalse(fit_gate(b,a))
        self.assertTrue(fit_gate(b,a,groups=groups))
        a[2]+=.005;self.assertFalse(fit_gate(b,a,groups=groups))
        a=b.copy();a[0]-=.02;self.assertFalse(fit_gate(b,a,groups=groups))
if __name__=='__main__':unittest.main()
