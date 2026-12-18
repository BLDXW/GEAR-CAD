"""Offline integration probes. Network and VGGT outputs are simulated."""
import unittest,tempfile,sys,json,os
from unittest.mock import patch
from pathlib import Path
import numpy as np
import gear10 as g
from solid09 import camera,render,build,mesh,png
from craft091 import fixture,convert
from refine09 import save,run

class InterfaceTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.src=self.d/'photos'
        self.src.mkdir()
        save(self.src/'plan.json',fixture())
        save(self.src/'steps.json',{'hole.r':1.})
        self.p=convert(fixture())
        self.tris=mesh(build(self.p))
        self.views=[]
        for i,eye in enumerate([[50,-30,90],[-10,42,90],[26,55,82],[45,40,95]]):
            v=camera(eye,[20,15,3])
            im=render(self.tris,v)
            (self.src/f'{i}.png').write_bytes(png(im))
            v.update(image=str(self.src/f'{i}.png'),group=str(i),split='fit' if i<3 else 'audit')
            (self.d/f'm{i}.png').write_bytes(png((im>0).astype('uint8')*255))
            v['mask']=str(self.d/f'm{i}.png')
            self.views.append(v)

    def infer(self,images,weights,device):
        n=len(images)
        _,_,A=g.vg.prepare([Path(v['image']) for v in self.views[:n]])
        pts=g.surface(self.tris)
        K=[];E=[];D=[]
        for v,a in zip(self.views,A):
            e=np.column_stack((v['R'],v['t']))
            k=a@v['K']
            xyz=pts@e[:,:3].T+e[:,3]
            uv=xyz@k.T
            x,y=np.rint(uv[:,:2]/uv[:,2:]).astype(int).T
            depth=np.zeros((518,518))
            depth[y,x]=xyz[:,2]
            K.append(k);E.append(e);D.append(depth)
        return np.array(K),np.array(E),np.array(D),np.ones_like(D)

    def craft(self,cmd,**kw):
        self.assertEqual(cmd[4],'_worker')
        self.assertEqual(len(json.loads(Path(cmd[-2]).read_text())['images']),3)
        save(Path(cmd[-1]),fixture())

    def test_photos(self):
        (self.d/'pipeline').mkdir()
        (self.d/'pipeline/app.py').touch()
        for mode in (3,4,5):
            with self.subTest(mode=mode):
                out=self.d/str(mode)
                args=['gear10.py',str(self.src),'--out',str(out),'--weights',str(self.src/'plan.json'),'--width','40']
                if mode>=4:args+=['--craft','--craft-root',str(self.d)]
                if mode==5:args+=['--live']
                with patch.object(sys,'argv',args),patch.dict(os.environ,OPENAI_API_KEY='dummy',GEAR_MODEL='mock',GEAR_KEY='dummy',GEAR_CHAT_URL='http://localhost/test'),patch.object(g.vg,'predict',self.infer),patch.object(g.subprocess,'run',self.craft),patch.object(g,'provider',return_value={'delta':{}}):
                    report=g.main()
                self.assertTrue((out/'gear/result.step').is_file())
                self.assertGreater(report['final_score'],.7)

    def test_provider(self):
        # Uneditable stock differs, so fit cannot reach 1 and triggers correction.
        self.p[0]['p']['w']=41
        save(self.d/'scene.json',dict(views=self.views,initial=self.p,steps={'hole.h':.1},locked=['plate']))
        calls=[]
        def fake(req,images):
            self.assertEqual(len(images),6)
            calls.append(1)
            return {'delta':{'hole.h':.05}}
        report=run(self.d/'scene.json',self.d/'ai',fake)
        self.assertEqual(len(calls),3)
        self.assertFalse(report['errors'])
        self.assertEqual(report['features'],self.p)
        report=run(self.d/'scene.json',self.d/'bad',lambda *_:{'delta':{'plate.w':-1}})
        self.assertTrue(report['errors'])
        self.assertEqual(report['features'],self.p)
    def test_chat_transport(self):
        from http.server import BaseHTTPRequestHandler,HTTPServer
        from threading import Thread
        from correction10 import provider
        seen=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path,self.headers['Authorization'],json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({'choices':[{'message':{'content':'{"delta":{}}'}}]}).encode())
        with HTTPServer(('127.0.0.1',0),Handler) as server:
            server.timeout=5
            t=Thread(target=server.handle_request,daemon=True)
            t.start()
            with patch.dict(os.environ,GEAR_CHAT_URL=f'http://127.0.0.1:{server.server_port}/v1/chat/completions',GEAR_KEY='test',GEAR_MODEL='mock'):
                self.assertEqual(provider({'test':True},[(self.src/'0.png').read_bytes()]),{'delta':{}})
            t.join(6)
        path,auth,req=seen[0]
        self.assertEqual((path,auth,req['model']),('/v1/chat/completions','Bearer test','mock'))
        self.assertEqual(req['messages'][0]['content'][1]['type'],'image_url')
