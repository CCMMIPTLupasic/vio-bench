from experiment import *
from bridge import bridge
def truth(n,a,mode,axis=False):
    d=np.load('inputs/'+n+'_lidar.npz');D=d['patch'].astype(float)
    stable=((D>0).sum(1)>=5)&(D.max(1)<1.1*np.where(D>0,D,np.inf).min(1))
    rho=np.zeros(len(a['points']))
    rho[d['ids'][stable]]=np.nanmedian(np.where(D[stable]>0,D[stable],np.nan),axis=1)
    r=rho[a['id']]
    g=a['gt'];t=a['time'];T=a['T'];K=a['K'];s=a['s'];j=a['t']
    body=bridge(a,t) if mode=='bridge' else Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    x=(cam[j].inv()*cam[s]).apply(ray);motion=cam[j].inv().apply(p[s]-p[j])
    X=x+motion*r[:,None]
    proj=X[:,:2]/np.maximum(.1,X[:,2:])*np.diag(K)[:2]+K[:2,2]
    h=(motion[:,:2]*x[:,2:]-motion[:,2:]*x[:,:2])*np.diag(K)[:2]
    ok=(norm(motion)>.02)&(norm(h)>1.e-7)&(x[:,2]>.1)
    u=h/np.maximum(1.e-10,norm(h)[:,None])
    valid=ok&(r>.025)&(r<1)&(X[:,2]>.1)&(proj>=0).all(1)&(proj<[640,400]).all(1)
    if axis:return u
    return np.where(valid,dot(a['target']-proj,u),np.nan),r

