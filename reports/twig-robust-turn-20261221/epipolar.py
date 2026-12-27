"""Estimate rotation from calibrated bearings without using the values of depth."""
from angles import setup,pairs,R,ROUTES
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def unit(x):
    return x/max(1.e-10,np.linalg.norm(x))
def linearize(X,Y,t,f):
    # Signed Sampson residual with fixed denominator in each GN step.
    L=np.cross(t,X);B=np.cross(Y,t)
    w=f/np.sqrt(1.e-12+.5*((L[:,:2]**2+B[:,:2]**2).sum(1)))
    e=np.sum(Y*L,1)*w
    J=np.c_[np.cross(X,B),np.cross(X,Y)]*w[:,None]
    return e,J
def solve(A,B,K,U,T,prior=1.5):
    if len(A)<20 or np.linalg.norm(T)<.025:return None
    f=K.diagonal()[:2];c=K[:2,2]
    X0=np.c_[(A-c)/f,np.ones(len(A))]
    Y=np.c_[(B-c)/f,np.ones(len(B))]
    x=np.einsum('ij,kj->ik',X0,U)
    t0=unit(T);F=f.mean()
    # Priors on small errors about gyro rotation and direction of displacement.
    s=np.r_[[F/prior]*3,[1/.1]*3]
    u=np.zeros(6)
    for width in [4.,2.,1.,.75,.75]:
        t=t0+u[3:]
        X=R.from_rotvec(u[:3]).apply(x)
        e,J=linearize(X,Y,t,F)
        w=1./(.5**2*(1.+(e/width)**2))
        H=np.einsum('ij,ik,i->jk',J,J,w)+np.diag(s*s)
        g=np.einsum('ij,i->j',J,e*w)+s*s*u
        du=np.linalg.solve(H,g)
        u-=du
    if np.sum(abs(e)<1.)<15 or not np.isfinite(u).all():return None
    return R.from_rotvec(u[:3])*R.from_matrix(U),np.linalg.inv(H)[:3,:3]
def get(n):
    D,K,T,C,t,obs=setup(n)
    pre=np.load('inputs/'+n+'-ref.npz')['pre']
    np.testing.assert_array_equal(pre[:,0],t)
    rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    v=cam[1:].inv().apply(p[:-1]-p[1:])
    epi=np.full((len(t)-1,3),np.nan);gyro=epi.copy();sd=epi.copy()
    for k in range(len(t)-1):
        U,pts=pairs(k,D,T,t,obs)
        if U is None:continue
        gyro[k]=(C*R.from_matrix(U).inv()*C.inv()).as_rotvec()
        f,b=pts
        A=np.vstack([f[:,2:4],b[:,4:6]])
        B=np.vstack([f[:,4:6],b[:,2:4]])
        result=solve(A,B,K,U,v[k])
        if result is None:continue
        est,P=result
        epi[k]=(C*est.inv()*C.inv()).as_rotvec()
        sd[k]=np.sqrt(P.diagonal())
    np.savez_compressed('result/'+n+'-epi.npz',epi=epi,gyro=gyro,sd=sd)
    print(n,len(epi),np.isfinite(epi[:,0]).sum(),np.rad2deg(np.nanmedian(sd,0)),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(get,['sand','ponds','city','m3ed','summer','winter','rosario']))
