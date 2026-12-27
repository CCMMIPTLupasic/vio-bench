import numpy as np
from rig.motion_bias import integrate
def solve(rows,K,R,aa,bb):
    A=[];b=[];f=np.diag(K)[:2]
    # q is the translation of the second camera in first-camera axes.
    for i,j,U,S in [(aa,bb,R.T,-R.T),(bb,aa,R,np.eye(3))]:
        a=rows[(rows[:,0]==i)&(rows[:,1]==j)]
        if len(a)==0:continue
        X=((a[:,2:4]-K[:2,2])/f)@U[:,:2].T+U[:,2]
        y=(a[:,4:6]-K[:2,2])/f
        M=np.zeros((len(a),2,3))
        M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-y*f
        A.append((M@S)*a[:,6,None,None])
        b.append(-np.einsum('ijk,ik->ij',M,X))
    if not b or sum(map(len,b))<12:return None
    A=np.vstack(A);b=np.vstack(b)
    prior=1./(1.+(A*A).sum((1,2))/1000)
    w=prior
    for s in (5.,3.,1.5,1.5,1.5,1.5):
        H=np.einsum('ijk,ijl,i->kl',A,A,w)
        rhs=np.einsum('ijk,ij,i->k',A,b,w)
        if np.linalg.cond(H)>1.e5:return None
        q=np.linalg.solve(H,rhs)
        r2=((A@q-b)**2).sum(1)
        w=prior/(1.+r2/(s*s))
    if (r2<9).sum()<12 or np.linalg.norm(q)>6:return None
    return q
def initialize(D,obs):
    t=D['t'];T=D['T'];C=T[:3,:3]
    R=integrate(t,D['stamps'],D['rates'])
    p=np.zeros((len(t),3));ok=[];vel=np.zeros(3);last=-np.inf
    for i in range(len(t)-1):
        new=(R[i].inv()*R[i+1]).as_matrix()
        q=solve(obs[i//2],D['K'],C.T@new@C,i%2,i%2+1)
        ok.append(q is not None)
        dt=t[i+1]-t[i]
        if q is not None:
            vel=(C@q+T[:3,3]-new@T[:3,3])/dt
            last=t[i+1]
        elif t[i+1]-last>.36+1.e-6:vel=np.zeros(3)
        p[i+1]=p[i]+R[i].apply(vel*dt)
    return np.c_[t,p,R.as_quat()],np.array(ok)
