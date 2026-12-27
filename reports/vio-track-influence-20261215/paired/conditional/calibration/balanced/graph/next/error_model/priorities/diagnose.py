"""Diagnostic use of reference orientations on M3ED only. No estimator edits."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from score import load,routes,align,pairs,rms,norm
import csv
def save(name,rows):
 with open(name,'w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def dot(a,b):return np.einsum('ij,ij->i',a,b)
def gravity(a,p,q):
 t=p[:,0]
 idx=a['stamps'].searchsorted(t)
 f=np.array([a['acc'][l:r].mean(0) if r>l else np.zeros(3) for l,r in zip(idx[:-1],idx[1:])])
 u=q[:-1].apply(f).mean(0)
 return u/np.linalg.norm(u)
def project(a,p):
 j,i=pairs(p[:,0],a['gt'])
 x=p[j,1:4]+R.from_quat(p[j,4:]).apply(a['lever'])
 v=a['gt'][i,1:4]
 U,_,V=np.linalg.svd(np.einsum('ij,ik->jk',x-x.mean(0),v-v.mean(0)))
 U[:,-1]*=np.sign(np.linalg.det(U@V));Q=U@V
 rot=R.from_matrix(Q.T)
 q=rot*R.from_quat(p[:,4:])
 e=align(x,v)-v
 return j,i,q,v,e,gravity(a,p,q)
def parts(n,variant,t,v,e,up):
 for off in (2,10,30):
    k=t.searchsorted(t+off);s=np.flatnonzero(k<len(t));s=s[(t[k[s]]-t[s])<off+.3]
    s=s[norm(v[k[s]]-v[s])>.5];d=e[k[s]]-e[s];gt=v[k[s]]-v[s];u=gt/norm(gt)[:,None]
    l=np.cross(u,up);l/=norm(l)[:,None];z=np.cross(u,l)
    x,y,h=[np.sqrt(np.mean(dot(d,vv)**2)) for vv in [u,l,z]]
    np.testing.assert_allclose(x*x+y*y+h*h,rms(d)**2)
    yield dict(ds=n,variant=variant,seconds=off,N=len(s),along=x,lateral=y,elevation=h)
def midpoint(q):
 return q[:-1]*R.from_rotvec(.5*(q[:-1].inv()*q[1:]).as_rotvec())
def oracle(a,p,variant):
 assert np.linalg.norm(a['lever'])==0.
 j,i,q,v,e,up=project(a,p)
 tt=p[:,0]
 gt=a['gt']
 t=.5*(tt[1:]+tt[:-1])
 g=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t)
 b=midpoint(R.from_quat(p[:,4:]))
 step=b.inv().apply(np.diff(p[:,1:4],axis=0))
 base=midpoint(q)
 err=g*base.inv()
 # Residual swing and twist: err = yaw * tilt, tilt has zero component around up.
 axis=np.broadcast_to(up,(len(b),3))
 quat=err.as_quat()
 twist=R.from_quat(np.c_[dot(quat[:,:3],axis)[:,None]*axis,quat[:,3]])
 tilt=twist.inv()*err
 for label,r in [('TWIG',base),('yaw',twist*base),('tilt',tilt*base),('full',g)]:
    dx=r.apply(step)
    np.testing.assert_allclose(norm(dx),norm(step),atol=1.e-10)
    path=np.vstack([np.zeros(3),np.cumsum(dx,axis=0)])[j]
    residual=align(path,v)-v
    if label=='TWIG':np.testing.assert_allclose(residual,e,atol=1.e-7)
    r10=list(parts('m3ed',variant,tt[j],v,residual,up))[1]
    yield dict(variant=variant,orientation=label,ape=rms(residual),along10=r10['along'],side10=r10['lateral'],elev10=r10['elevation'])
if __name__=='__main__':
 rows=[];test=[]
 for variant in ('main','wide'):
    for n in routes:
        a=load(n,variant)
        p=np.load(Path('..')/(n+'-'+variant+'-checked.npz'))['p']
        j,i,q,v,e,up=project(a,p)
        rows+=list(parts(n,variant,p[j,0],v,e,up))
        if n=='m3ed':test+=list(oracle(a,p,variant))
 save('components.csv',rows)
 save('oracle.csv',test)
