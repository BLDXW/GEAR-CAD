"""GEAR 1.1 analytic evidence adapter: box stock + disjoint axial cuts.
Calibrated orthographic or pinhole projections. Unsupported CAD is never silently coerced.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from gei import Atom,weights,finite

FRONTS=((1,1,1),(-1,-1,-1),(-1,1,-1),(1,-1,1))
SCALE=.55

class Unsupported(ValueError): pass

class BoxBores:
    def __init__(self,plan):
        if any(f.get('axis','z') != 'z' for f in plan) or not 1<=len(plan)<=9 or plan[0]['op']!='box' or any(f['op']!='cut_cylinder' for f in plan[1:]):
            raise Unsupported('Adaptive 1.1 supports a rectangular stock and up to eight vertical through bores')
        self.plan=deepcopy(plan);b=plan[0]['p'];w=float(b['w']);h=float(b['h'])
        self.width=w;self.center=np.array([b['x'],b['y'],b['z']+h/2],float)
        if not w>0 or w<max(b['l'],h):raise Unsupported('Longest stock X axis is the normalized scale gauge')
        q=[b['l']/w,h/w];self.fields=[plan[0]['id']+'.l',plan[0]['id']+'.h']
        for f in plan[1:]:
            z=f['p']
            if z['z']>b['z']+1e-7 or z['z']+z['h']<b['z']+h-1e-7:raise Unsupported('Blind or partial cutters require separate structural evidence')
            q.extend([z['r']/w,(z['x']-b['x'])/w,(z['y']-b['y'])/w]);self.fields.extend(f['id']+'.'+k for k in ('r','x','y'))
        self.q=finite(q)
        if not self.valid(self.q):raise Unsupported('Initial stock/bore clearance outside certified adapter')
    def valid(self,q):
        if len(q)!=len(self.q) or not np.isfinite(q).all():return False
        l,h=q[:2]
        if not (.12<l<=1 and .05<h<=1):return False
        circles=[]
        for k in range(2,len(q),3):
            r,x,y=q[k:k+3]
            if not (.004<r<.24 and abs(x)+r<.495 and abs(y)+r<l/2-.004):return False
            if any((x-u)**2+(y-v)**2<=(r+a+.006)**2 for a,u,v in circles):return False
            circles.append((r,x,y))
        return True
    def program(self,q):
        if not self.valid(q):raise ValueError('Invalid stock or intersecting/outside bores')
        p=deepcopy(self.plan);b=p[0]['p'];w=self.width;old_b=self.plan[0]['p'];height_changed=abs(q[1]-self.q[1])>1e-12
        if abs(q[0]-self.q[0])>1e-12:b['l']=float(q[0]*w)
        if height_changed:b['h']=float(q[1]*w);b['z']=float(self.center[2]-b['h']/2)
        for f,k in zip(p[1:],range(2,len(q),3)):
            a=f['p'];r,x,y=q[k:k+3]
            if abs(r-self.q[k])>1e-12:a['r']=float(r*w)
            if abs(x-self.q[k+1])>1e-12:a['x']=float(b['x']+x*w)
            if abs(y-self.q[k+2])>1e-12:a['y']=float(b['y']+y*w)
            if height_changed:
                lo=old_b['z']-a['z'];hi=a['z']+a['h']-(old_b['z']+old_b['h']);a['z']=float(b['z']-lo);a['h']=float(b['h']+lo+hi)
        return p

class ChannelStock:
    """Face-anchored axial cuts. Preserve blind depths, offsets and groove topology."""
    def __init__(self, plan):
        if not 2 <= len(plan) <= 33 or plan[0]['op'] != 'box':
            raise Unsupported('Expected box stock with up to 32 axial cutters')
        self.plan = deepcopy(plan)
        b = plan[0]['p']
        self.width = w = b['w']
        self.center = np.array([b['x'], b['y'], b['z'] + b['h']/2])
        self.size = np.array([w,b['l'],b['h']])/w
        self.fields = [plan[0]['id']+'.l',plan[0]['id']+'.h']
        q = list(self.size[1:])
        self.cuts = []
        for f in plan[1:]:
            if f['op'] != 'cut_cylinder' or f.get('axis','z') not in ('x','y','z'):
                raise Unsupported('Expected axial cylinder cuts')
            a = 'xyz'.index(f.get('axis','z'))
            u,v = [i for i in range(3) if i != a]
            p = f['p']
            pos = (np.array([p[k] for k in 'xyz'])-self.center)/w
            end = pos[a]+p['h']/w
            half = self.size/2
            low,high = pos[a]<=-half[a]+1e-10, end>=half[a]-1e-10
            if not (low or high):
                raise Unsupported('Enclosed cavity')
            # Both endpoints of a blind bore follow the entry face.
            anchors = np.zeros(3)
            anchors[a] = -1 if low else 1
            for i in (u,v):
                if abs(abs(pos[i])-half[i]) < 1e-10:
                    anchors[i] = np.sign(pos[i])
            self.cuts.append((a,u,v,pos,end,anchors,1 if high else -1))
            self.fields.append(f['id']+'.r')
            q.append(p['r']/w)
        self.q = finite(q)
        if not self.valid(self.q):
            raise Unsupported('Unsupported cutter clearance or overlap')

    def geometry(self,q):
        delta = (np.array([1.,q[0],q[1]])-self.size)/2
        for radius,(a,u,v,pos,end,anchors,side) in zip(q[2:],self.cuts):
            yield a,u,v,pos+anchors*delta,end+side*delta[a],radius

    def valid(self,q):
        if len(q)!=len(self.q) or not np.isfinite(q).all() or not (.12<q[0]<=1 and .05<q[1]<=1):
            return False
        half = np.array([1.,q[0],q[1]])/2
        boxes = []
        for j,(a,u,v,pos,end,r) in enumerate(self.geometry(q)):
            if not .004<r<.24 or min(end,half[a])-max(pos[a],-half[a])<.002:
                return False
            for i in (u,v):
                if not self.cuts[j][5][i] and abs(pos[i])+r >= half[i]-.002:
                    return False
            if self.cuts[j][5][a] > 0 and pos[a]<=-half[a]+.002:
                return False
            if self.cuts[j][6] < 0 and end>=half[a]-.002:
                return False
            lo,hi = pos-r,pos+r
            lo[a],hi[a] = pos[a],end
            if any(np.all(lo<y+.002) and np.all(hi>x-.002) for x,y in boxes):
                return False
            boxes.append((lo,hi))
        return True

    def program(self,q):
        if not self.valid(q):
            raise ValueError('Invalid channel geometry')
        result = deepcopy(self.plan)
        w = self.width
        b = result[0]['p']
        if q[0]!=self.q[0]:
            b['l']=float(q[0]*w)
        if q[1]!=self.q[1]:
            b.update(h=float(q[1]*w),z=float(self.center[2]-q[1]*w/2))
        for f,new,old in zip(result[1:],self.geometry(q),self.geometry(self.q)):
            a,u,v,pos,end,r = new
            p = f['p']
            for i,key in enumerate('xyz'):
                if pos[i]!=old[3][i]:
                    p[key]=float(self.center[i]+pos[i]*w)
            if r!=old[5]:
                p['r']=float(r*w)
            if abs(end-pos[a]-(old[4]-old[3][a]))>1e-12:
                p['h']=float((end-pos[a])*w)
        return result

    def render(self,q,p,d,start,end,hit,lab):
        # Only the cutter containing the stock entry can expose a deeper surface.
        # Disjoint bounds guarantee its exit cannot be inside another cutter.
        t = start.copy()
        for j,(a,u,v,c,top,r) in enumerate(self.geometry(q)):
            x,y = p[...,u]-c[u],p[...,v]-c[v]
            A = d[...,u]**2+d[...,v]**2
            B = x*d[...,u]+y*d[...,v]
            C = x*x+y*y-r*r
            D = B*B-A*C
            parallel = A<1e-14
            den = np.where(parallel,1.,A)
            root = np.sqrt(np.maximum(0.,D))
            wall = np.where(parallel,np.inf,(-B+root)/den)
            da = d[...,a]
            flat = abs(da)<1e-12
            cap = np.where(flat,np.inf,(np.where(da>0,top,c[a])-p[...,a])/np.where(flat,1.,da))
            z = p[...,a]+start*da
            inside = hit & (z>=c[a]-1e-10) & (z<=top+1e-10) & (cap>start+1e-10)
            inside &= np.where(parallel,C<0,(D>0)&(start>=(-B-root)/den-1e-10)&(start<wall))
            t = np.where(inside,np.minimum(wall,cap),t)
            lab = np.where(inside,4+2*j+(cap<wall),lab)
        hit &= t<end-1e-9
        lab = np.where(hit,lab,0).astype('uint8')
        return hit,edge(lab),lab


def edge(labels):
    e=np.zeros(labels.shape,bool);e[1:]|=labels[1:]!=labels[:-1];e[:,1:]|=labels[:,1:]!=labels[:,:-1];return e

def dist(e):return cv2.distanceTransform((~e).astype('uint8'),cv2.DIST_L2,5)
def signed(mask):return dist(~mask)-dist(mask)
def fill(mask):
    cs,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=np.zeros(mask.shape,'uint8');cv2.drawContours(out,cs,-1,1,cv2.FILLED);return out.astype(bool)

def basis(front):
    d=finite(front);d/=np.linalg.norm(d);u=np.cross(d,[0.,0.,1.]);
    if np.linalg.norm(u)<1e-9:u=np.array([1.,0,0])
    u/=np.linalg.norm(u);v=np.cross(d,u);v/=np.linalg.norm(v);return u,v,d

class Observation:
    def __init__(self,item,adapter,maxsize=256):
        self.item=item;self.adapter=adapter;self.camera=item.get('projection','pinhole');self.group=str(item['group']);self.image=str(Path(item['image']).resolve())
        rgb=Image.open(item['image']).convert('RGB');ow,oh=rgb.size
        if (item.get('width',ow),item.get('height',oh))!=(ow,oh):raise ValueError('resolution mismatch')
        size=(max(8,int(round(ow*min(1,maxsize/max(ow,oh))))),max(8,int(round(oh*min(1,maxsize/max(ow,oh))))))
        rgb=np.asarray(rgb.resize(size,Image.Resampling.BOX));mask=Image.open(item['mask']).convert('L')
        if mask.size!=(ow,oh):raise ValueError('mask resolution mismatch')
        self.mask=np.asarray(mask.resize(size,Image.Resampling.NEAREST))>127
        if not .02<self.mask.mean()<.95:raise ValueError('unreliable foreground mask')
        self.h,self.w=self.mask.shape;self.size=max(self.h,self.w);self.outer=fill(self.mask);self.outer_edge=edge(self.outer)
        ch=rgb.astype(np.int16)
        if self.camera=='orthographic':
            observed=((ch[:,:,0]>ch[:,:,1]+10)&(ch[:,:,0]>ch[:,:,2]+10)) | ((ch.max(axis=2)<150)&(ch.max(axis=2)-ch.min(axis=2)<28))
        else:
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);observed=cv2.Canny(gray,45,110)>0
            observed &= cv2.erode(self.mask.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
        self.edges=observed|edge(self.mask);self.edge_dt=dist(self.edges)
        self.inner=self.edges&(dist(self.outer_edge)>3)&self.outer
        self.edge_coverage=int(self.inner.sum())
        self.shape=(self.h,self.w)
        self._original_size=(ow,oh);self._pixel_size=size
        self.p,self.d=self.rays()
    def rays(self,mode=None):
        item=self.item;ow,oh=self._original_size;w,h=self._pixel_size
        if self.camera=='orthographic':
            if w!=h:raise ValueError('orthographic benchmark expects square images')
            u,v,d=basis(item['front']);s=(np.arange(w)+.5-w/2)*(2*float(item.get('parallel_scale',SCALE))/w)
            x,y=np.meshgrid(s,s);return x[:,:,None]*u+y[:,:,None]*v,d
        K=finite(item['K']);R=finite(item['R']);t=finite(item['t']).reshape(3)
        if K.shape!=(3,3) or R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0 or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]):raise ValueError('invalid camera')
        K=K.copy();K[0]*=w/ow;K[1]*=h/oh
        # Camera modes: pose relative to the stock, then focal length. The camera itself is not changed by refinement.
        C=-R.T@t
        if mode is not None:
            k,delta=mode
            if k<3:
                a=np.zeros(3);a[k]=delta;R=Rotation.from_rotvec(a).as_matrix()@R
            elif k<6:
                C=C.copy();C[k-3]+=delta*self.adapter.width
            else:K[:2,:2]*=np.exp(delta)
        X,Y=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);pix=np.stack([X,Y,np.ones_like(X)],axis=-1)
        direction=(pix@np.linalg.inv(K).T)@R
        origin=(C-self.adapter.center)/self.adapter.width
        return np.broadcast_to(origin,(h,w,3)),direction
    def render(self,q,mode=None):
        p,d=(self.p,self.d) if mode is None else self.rays(mode)
        extent=np.array([.5,q[0]/2,q[1]/2]);small=abs(d)<1e-12;safe=np.where(small,1.,d)
        t1=(-extent-p)/safe;t2=(extent-p)/safe
        near=np.where(small,-np.inf,np.minimum(t1,t2));far=np.where(small,np.inf,np.maximum(t1,t2))
        start=near.max(axis=2);end=far.min(axis=2);lab=near.argmax(axis=2)+1
        hit=(start<end)&~np.any(small&(abs(p)>extent),axis=2)
        if self.camera=='pinhole':hit &= start>0
        if isinstance(self.adapter,ChannelStock):
            return self.adapter.render(q,p,d,start,end,hit,lab)
        t=start.copy();A=d[...,0]**2+d[...,1]**2;parallel=A<1e-14;den=np.where(parallel,1.,A)
        for j,k in enumerate(range(2,len(q),3)):
            r,cx,cy=q[k:k+3];xx=p[:,:,0]-cx;yy=p[:,:,1]-cy;B=xx*d[...,0]+yy*d[...,1];C=xx*xx+yy*yy-r*r
            D=B*B-A*C;root=np.sqrt(np.maximum(D,0));lo=(-B-root)/den;hi=(-B+root)/den
            inside=hit&~parallel&(D>0)&(t>=lo-1e-9)&(t<hi)
            t=np.where(inside,hi,t);lab=np.where(inside,4+j,lab);hit &= ~(parallel&(C<0))
        hit &= t<end-1e-9;lab=np.where(hit,lab,0).astype('uint8')
        return hit,edge(lab),lab
    def measures(self,q):
        mask,edges,_=self.render(q);outer=fill(mask)
        iou=lambda a,b:float((a&b).sum()/max(1,(a|b).sum()))
        m=iou(mask,self.mask);o=iou(outer,self.outer)
        cap=.12*self.size
        e=1. if not edges.any() else .5*(np.minimum(self.edge_dt[edges],cap).mean()+np.minimum(dist(edges)[self.edges],cap).mean())/self.size
        return dict(loss=float(1-m+8*e),mask_iou=m,outer_iou=o,edge_error=float(e))
    def supports(self):
        if self.camera!='orthographic':return []
        q=np.column_stack(np.where(self.outer))[:,::-1].astype(float);xy=(q+.5-[self.w/2,self.h/2])*2*float(self.item.get('parallel_scale',SCALE))/self.w
        u,v,_=basis(self.item['front']);rows=[]
        for j,t in enumerate(np.linspace(0,2*np.pi,36,endpoint=False)):
            a=np.array([np.cos(t),np.sin(t)]);vals=xy@a;mx=vals.max();ix=np.where(vals>=mx-2*SCALE/self.w*.6)[0]
            if np.any((q[ix]<2)|(q[ix]>[self.w-3,self.h-3])):continue
            rows.append((.5*np.abs(a[0]*u+a[1]*v),float(mx),j))
        return rows

def metrics(views,q):
    records=[v.measures(q) for v in views]
    return {**{k:float(np.mean([r[k] for r in records])) for k in records[0]},'views':records}

class ResidualFrame:
    """Fixed pixel evidence, disjoint envelope/internal-edge rows; no audit access."""
    def __init__(self,views,q,channel):
        self.views=views;self.channel=channel;self.inds=[];self.atoms=[];self.target=[]
        for i,v in enumerate(views):
            m,e,_=v.render(q);outer=fill(m);step=max(2,v.size//48)
            if channel=='outer':
                ref=signed(v.outer);near=(abs(ref)<12)|(abs(signed(outer))<12)
            else:
                ref=np.minimum(v.edge_dt,18.);near=v.outer&(dist(v.outer_edge)>3)&((v.edge_dt<12)|(dist(e)<12))
            grid=np.zeros(near.shape,bool);grid[::step,::step]=True;y,x=np.where(near&grid)
            if len(y)<12:raise Unsupported('Insufficient fixed '+channel+' evidence in view '+str(i))
            self.inds.append((y,x));self.target.append(ref[y,x]/1.5)
            for j,(yy,xx) in enumerate(zip(y,x)):
                key=f'{i}:{yy}:{xx}:{channel}';self.atoms.append(Atom(key,v.group,str(i),channel,key,'mask' if channel=='outer' else 'edge',1.))
        self.w=weights(self.atoms)
    def residual(self,q,mode=None):
        rows=[]
        for i,v in enumerate(self.views):
            m,e,_=v.render(q,mode[1:] if mode is not None and mode[0]==i else None)
            z=signed(fill(m)) if self.channel=='outer' else np.minimum(dist(e),18.)
            y,x=self.inds[i];rows.append(z[y,x]/1.5-self.target[i])
        return np.concatenate(rows)
