from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from score import score, routes, delta, norm, rms
import csv,os
root=Path(__file__).resolve().parent

def load(n,v='main'):
    with np.load(root/f'{n}-{v}-input.npz') as z:
        a={k:z[k] for k in z.files}
    a['ds']=n;a['variant']=v
    return a
def write(name,rows):
    target=root/name
    temp=target.with_suffix('.tmp'+str(os.getpid()))
    with temp.open('w') as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
    temp.replace(target)
def read(name):
    with open(root/name) as f:return list(csv.DictReader(f))

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def vecmul(a,b):
    return np.einsum('...ij,...j->...i',a,b)
def dot(a,b):
    return np.einsum('...i,...i->...',a,b)
def rotate(y,d,scale=1.):
    rot=R.from_rotvec(.5*(d[:-1]+d[1:]))
    steps=rot.apply(np.diff(y[:,1:4],axis=0))*np.broadcast_to(scale,len(y)-1)[:,None]
    return np.c_[y[:,0],np.vstack([np.zeros(3),np.cumsum(steps,axis=0)])+y[0,1:4],(R.from_rotvec(d)*R.from_quat(y[:,4:])).as_quat()]
def publish(a,y):
    # The publisher updates only at packet endpoints. Replicate HorizonScale exactly.
    x=a['native'][:len(y):2];z=y[::2];t=x[:,0]
    active=np.isfinite(a['at']);out=a['head'].copy()
    i=t.searchsorted(a['at'][active]);assert np.array_equal(t[i],a['at'][active])
    l=np.maximum(0,t.searchsorted(t-1.,side='right')-1)
    u=norm(np.diff(x[:,1:4],axis=0));v=norm(np.diff(z[:,1:4],axis=0))
    w=np.minimum(1.,.12/np.maximum(abs(v/np.maximum(u,1.e-8)-1.),1.e-6))
    w[u<1.e-6]=0.
    def sums(u):
        s=np.r_[0.,np.cumsum(w*u)]
        return s-s[l]
    ratio=(sums(v)+.5)/(sums(u)+.5)
    dist=norm(x[:,1:4]-x[l,1:4])
    factor=1.+(ratio-1.)/(1.+(1./np.maximum(dist,1.e-6))**4)
    rot=(R.from_quat(z[:,4:])*R.from_quat(x[:,4:]).inv())[i]
    out[active,1:4]=z[i,1:4]+factor[i,None]*rot.apply(out[active,1:4]-x[i,1:4])
    out[active,4:]=(rot*R.from_quat(out[active,4:])).as_quat()
    return out

def evaluate(a,y,model):
    p=publish(a,y)
    assert np.isfinite(p).all()
    r,_=score(a['ds'],a,p,y)
    return dict(ds=a['ds'],variant=a['variant'],model=model,**r)
def signal(a,span=5.,smooth=.5):
    y=a['post'];t=y[:,0];p=y[:,1:4];I=a['tilt'][:,:3]
    b=np.minimum(t.searchsorted(t-smooth),np.maximum(0,np.arange(len(y))-1))
    i=t.searchsorted(t-span);dt=t-t[i]
    v=(p-p[b])/np.maximum(.001,t-t[b])[:,None]
    raw=(I+I[b])*.5
    L=np.r_[0.,np.cumsum(norm(np.diff(p,axis=0)))]
    return dict(t=t,i=i,v=v,b=b,raw=raw,dt=dt,speed=(L-L[i])/np.maximum(dt,.001),valid=(dt>=span-.3)&(b[i]>0)&(t[b[i]]>=a['stamps'][0]))
def correct(a,z,velocity=True,tau=15.,speed=3.,power=4.,limit=.05):
    t=z['t'];i=z['i'];dt=z['dt']
    q=z['raw']-z['v']*float(velocity)
    imp=q-q[i];g=unit(imp);mag=norm(imp)/np.maximum(dt,.001)
    valid=z['valid']&(mag>6)&(mag<14)
    up=unit(np.cumsum(g*(valid*np.exp(-(t-t[0])/tau))[:,None],axis=0))
    tilt=np.cross(g,up)
    w=valid/(1.+(z['speed']/speed)**power)
    change=tilt*(w*np.minimum(1.,limit/np.maximum(norm(tilt),1.e-9)))[:,None]
    return change,g,up,w
