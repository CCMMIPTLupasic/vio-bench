"""GT-decomposition for diagnosis only. Never used by the predictions in graph.py."""
from graph import *
from stats import ci
def summary(t,p,q):
    p=p-p.mean(0);q=q-q.mean(0)
    k=(p*q).sum()/(q*q).sum()
    u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
    d=p[u]-p[v];e=q[u]-q[v]-d
    unit=d/norm(d)[:,None]
    along=(unit*e).sum(1)[:,None]*unit
    return dict(ape=rms(q-p),k=k,sim3=rms(k*q-p),length=norm(np.diff(q,axis=0)).sum(),along=rms(along),across=rms(e-along))
FB=63.455814478881045
def patch(D):
    # Per-scan median of supported 3x3 patches. Reject mixed depth.
    count=(D>0).sum(-1)
    lo=np.where(D>0,D,np.inf).min(-1)
    ok=(count>=5)&(D.max(-1)<1.10*lo)
    m=np.stack([8-(count-1)//2,8-count//2],axis=-1)
    median=np.take_along_axis(np.sort(D,axis=-1),np.minimum(m,8),axis=-1).mean(-1)
    return np.where(ok,median,0)
def depths(key):
    ref=np.load('inputs/'+key+'-depth.npz')
    q=ref['patches'].astype(float);d=patch(q)
    center=q[:,0,4]
    consistent=(np.min(d,axis=1)>0)&(np.max(d,axis=1)<1.1*np.min(d,axis=1))
    return dict(patch=d[:,0],center=center,stable=np.where(consistent,np.median(d,axis=1),0),
                sync=np.where(abs(ref['dt'])<.010,d[:,0],0),
                pooled=np.median(d,axis=1))
def subset(key,which):
    a=read(key)
    dep=depths(key)[which]
    mask=(dep>FB/40)&(dep<FB)&(a['rho']>0)
    return a,dep,mask
def projected(x,translation,inv,f,c):
    z=x+translation*inv[:,None]
    return z[:,:2]/z[:,2:]*f+c,z[:,2]
def projections(a,ix,i,j,rays,rgb,p,f,dep):
    x=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src']))
    motion=rgb[j].inv().apply(p[i]-p[j])[ix]
    c=np.load('inputs/m3ed-obs.npz')['K'][:2,2]
    base=x[:,:2]/x[:,2:]*f+c
    lidar,z=projected(x,motion,dep/FB,f,c)
    stereo,zs=projected(x,motion,a['rho'],f,c)
    unit=(lidar-base)/np.maximum(norm(lidar-base)[:,None],1.e-10)
    return lidar,stereo,unit,norm(lidar-base),z,zs
def predictions(a):
    return {'latest':a['coords'][np.arange(len(a['count'])),a['count']-1],'first':a['coords'][:,0]}
