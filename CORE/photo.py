"""One transaction, calibrated views, trusted stock, fixed pose and hole centres."""
import json,hashlib,sys
from pathlib import Path
from image_io import read_image
from dataclasses import replace
import numpy as np
import cv2
from gei import Atom
from eac import solve,dump
from plate import example
from kernel import build,require,spec
from history import Versions,load
from rim import geometry,detect,camera_in_cad

import vista

class Photo:
    score_mode='vista'
    vista_eps=vista.EPS
    locked=()
    def __init__(self,root,manifest,p):
        self.frames={}
        self.vista_log=[]
        self.fit_rows=[]; self.audit_rows=[]; self.obs={}; self.samples={}; self.views={}
        self.context=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
        self.direct_keys=set()
        self.joint=manifest.get('joint_xy') is True
        self.information_log=[]
        self.minimum=manifest.get('minimum_sensitivity',.1)
        self.extra_measurements={}
        target=manifest['target']
        seen=set()
        for i,v in enumerate(manifest['views']):
            im=read_image(str(root/v['image']),0)
            require(im is not None,'missing image')
            fingerprint=hashlib.sha256(im.tobytes()).hexdigest()
            require(fingerprint not in seen,'duplicate photo')
            seen.add(fingerprint)
            K,R,t=[np.asarray(v[k],float) for k in ['K','R','t']]
            require(K.shape==R.shape==(3,3) and t.shape==(3,) and np.isfinite(t).all()
                and np.isfinite(K).all() and K[0,0]>0 and K[1,1]>0 and np.allclose(K[2],[0,0,1])
                and np.allclose(R.T@R,np.eye(3),atol=1e-5) and np.linalg.det(R)>0,'camera')
            mask=None
            if 'mask' in v:
                mask=read_image(str(root/v['mask']),0)
                require(mask is not None and mask.shape==im.shape,'mask')
            split=v['split']
            require(split in ('fit','audit'),'split')
            match=detect(p,target,im,K,R,t,manifest.get('band',9),mask,self.joint)
            if split=='audit':
                require(match is not None,'missing audit rim')
                self.frames[str(i)]=vista.photo_frame(im,mask,K,R,t,p,target)
            if match is None: continue
            view=str(i)
            self.views[view]=(K,R,t,match)
            for j in range(len(match['theta'])):
                key=f'{view}/{j}'
                a=Atom(key,v['group'],view,target,f'{fingerprint}/{j}','edge',1.)
                (self.fit_rows if split=='fit' else self.audit_rows).append(a)
                self.obs[key]=('radius',match['radius'],match['tol'])
                if self.joint:
                    self.extra_measurements[key]=[(k,match[k],match['tol']) for k in ('x','y')]
                self.samples[key]=j
                if manifest.get('trusted_calibration') is True: self.direct_keys.add(key)
        groups=[{a.group for a in rows} for rows in (self.fit_rows,self.audit_rows)]
        require(len(groups[0])>=2 and groups[1] and groups[0].isdisjoint(groups[1]),'insufficient independent support')
        for rows in (self.fit_rows,self.audit_rows):
            if self.joint:
                for j in (0,1):
                    entries=[self.extra_measurements[a.key][j] for a in rows]
                    require(max(y-s for _,y,s in entries)<=min(y+s for _,y,s in entries),"conflicting centers")
            require(max(self.obs[a.key][1]-self.obs[a.key][2] for a in rows)<=
                    min(self.obs[a.key][1]+self.obs[a.key][2] for a in rows),'conflicting radii')
        centers=[-R.T@t for i,(K,R,t,_) in self.views.items() if any(a.view==i for a in self.fit_rows)]
        _,_,h,holes=spec(p)
        x,y=holes[target][:2]
        rays=np.array(centers)-[x,y,h]
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        require(np.min(rays@rays.T)<np.cos(np.deg2rad(5)),'near-duplicate fit poses')
    def valid(self,p):
        build(p)
        return True
    def bounds(self,n):
        if n.op=='box': return {}
        return {k:(.00001,1e5,1.) for k in (('x','y','radius') if self.joint else ('radius',))}
    def options(self,p,target): return {}
    def residuals(self,p,rows,poses=None):
        cache={}
        for a in rows:
            if a.view in cache: continue
            K,R,t,m=self.views[a.view]
            if poses is not None: R,t=poses[a.view]
            P,_=geometry(p,a.owner,m['theta'],K,R,t)
            cache[a.view]=np.sum(m['normal']*(P-m['uv']),axis=1)
        return {a.key:float(cache[a.view][self.samples[a.key]]) for a in rows}
    def fit_camera(self,p,R,t):
        poses={v:camera_in_cad(R[i],t[i],self.alignment) for i,v in enumerate(self.fit_order)}
        return list(self.residuals(p,self.fit_rows,poses).values()),'fixed_rim'
    def fit(self,p):
        rows=self.fit_rows
        return list(self.residuals(p,rows).values()),'fixed_rim',np.empty((len(rows),0))
    def audit(self,p):
        rows=self.audit_rows
        data=self.residuals(p,rows)
        metrics={v:f(p) for v,f in self.frames.items()}
        self.vista_log.append(metrics)
        scores={v:m['score'] for v,m in metrics.items()}
        return data,scores

def run(file,out):
    file=Path(file); out=Path(out)
    cfg=json.loads(file.read_text(encoding='utf8'))
    p=load(json.dumps(cfg['baseline']))
    build(p)
    try: host=Photo(file.parent,cfg,p)
    except ValueError as exc: return dict(status='unknown',reason=str(exc))
    if 'ba' in cfg:
        with np.load(file.parent/cfg['ba']) as z:
            host.camera_state=dict(z)
        state=host.camera_state
        host.alignment=cfg.get("alignment",{})
        host.fit_order=[str(i) for i,v in enumerate(cfg['views']) if v['split']=='fit']
        require([Path(cfg['views'][int(i)]['image']).name for i in host.fit_order]==list(state['names']),'BA order')
        for j,i in enumerate(host.fit_order):
            view=cfg['views'][int(i)]
            rot,tr=camera_in_cad(state['R'][j],state['t'][j],host.alignment)
            require(np.allclose(view['R'],rot) and np.allclose(view['t'],tr),'BA frame mismatch')
            if i in host.views:
                require(np.allclose(host.views[i][0],state['K'][j]),'K mismatch')
        host.camera_prior=cfg['prior']
    out.mkdir(parents=True,exist_ok=False)
    import csv
    with (out/'matches.csv').open('w',newline='') as file_out:
        writer=csv.writer(file_out)
        writer.writerow(['view','split','azimuth_rad','pixel_x','pixel_y','nx','ny'])
        for i,(_,_,_,m) in host.views.items():
            for angle,uv,normal in zip(m['theta'],m['uv'],m['normal']):
                writer.writerow([i,cfg['views'][int(i)]['split'],angle,*uv,*normal])
    db=Versions(out/'versions.sqlite',p)
    try:
        status,q=solve(db,host,cfg['target'],replace(example,renders=2000,vista_tol=vista.DELTA),audit_id='holdout')
        if any(d['unresolved'] for d in host.information_log) and status=='unchanged':
            status='unknown'
        result={'vista':dict(epsilon=vista.EPS,delta=vista.DELTA,passes=host.vista_log),'information':host.information_log,'xy':list(spec(q)[3][cfg['target']][:2]),'status':status,'views':{v:dict(points=len(m['uv']),radius=m['radius'],tolerance=m['tol'])
                    for v,(_,_,_,m) in host.views.items()},'hole_type_evidence':'unknown',
                'radius':spec(q)[3][cfg['target']][2]}
        if status=='accept':
            db.export(out/'candidate.step')
            (out/'candidate.json').write_text(dump(q))
        (out/'report.json').write_text(json.dumps(result,indent=2))
        return result
    finally: db.db.close()

def demo(folder,joint=False):
    from cad_demo import initial
    root=Path(folder)
    root.mkdir(parents=True,exist_ok=False)
    views=[]
    for i,C in enumerate([[10,15,70],[30,14,68],[16,33,72],[2,5,70]]):
        C=np.array(C,float)
        z=np.array([20,15,8])-C;z/=np.linalg.norm(z)
        x=np.cross(z,[0,1,0]);x/=np.linalg.norm(x)
        R=np.stack([x,np.cross(z,x),z]); t=-R@C
        K=np.array([[740.,0,320],[0,740,240],[0,0,1]])
        H=K@np.column_stack((R[:,0],R[:,1],t+8*R[:,2]))
        # Independent planar texture, true radius 3.4, rasterized at 40 pixels/mm.
        tex=np.full((1200,1600),208,np.uint8)
        for u,r in [(400,136),(1200,80)]: cv2.circle(tex,(u,600),r,40,-1,cv2.LINE_AA)
        im=cv2.warpPerspective(tex,H@np.diag([.025,.025,1]),(640,480))
        im=cv2.GaussianBlur(im,(5,5),.9)
        (root/f'{i}.png').write_bytes(cv2.imencode('.png',im)[1].tobytes())
        views.append(dict(image=f'{i}.png',K=K.tolist(),R=R.tolist(),t=t.tolist(),
                          split='fit' if i<2 else 'audit',group=f'g{i}'))
    f=root/'scene.json'
    baseline=json.loads(dump(initial))
    if joint:
        baseline[1]['args']=[(k,{'x':10.18,'y':14.85,'radius':3.2}.get(k,v)) for k,v in baseline[1]['args']]
    f.write_text(json.dumps(dict(target='A',joint_xy=joint,baseline=baseline,trusted_calibration=True,views=views),indent=2))
    return run(f,root/'result')

if __name__=='__main__':
    print(json.dumps(demo(sys.argv[2],sys.argv[1]=='--joint') if sys.argv[1] in ('--demo','--joint') else run(*sys.argv[1:]),indent=2))
