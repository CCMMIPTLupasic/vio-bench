"""Experimental joint velocity/rotation/scale/bias update. No reference data."""
from dataclasses import dataclass
from unittest.mock import patch
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.transform import Rotation
from native import velocity_window as vw
from adaptive import pair
from ray_fit import unit

@dataclass(frozen=True)
class Spec:
    accel:str='ind'
    endpoint:float=0.
    nhc:bool=False
    ngain:float=1.
    slope:float=0.
    tau:float=0.
    share:float=0.

def tri(widths,physical=False):
    """Integral of two adjacent triangular velocity kernels, in seconds."""
    h=np.asarray(widths)
    a=np.diag((h[1:]+h[:-1])/3)
    b=np.diag(h[1:-1]/6,1)
    a+=b+b.T
    if not physical:
        d=1/np.sqrt(np.diag(a))
        a*=np.outer(d,d)
    return a

def inverse(a):
    return cho_solve(cho_factor(a,check_finite=False),np.eye(len(a)),check_finite=False)

def skew(v):
    x,y,z=v.T
    zero=np.zeros_like(x)
    return np.stack((zero,-z,y,z,zero,-x,-y,x,zero),1).reshape(-1,3,3)

def assemble(nodes,pairs,means):
    n=len(nodes);d=7*n+9
    A=np.zeros((d,d));b=np.zeros(d)
    A[-9:,-9:]=vw._SHARED
    i=7*np.arange(n)[:,None]+np.arange(7)
    A[i[:,:,None],i[:,None,:]]=np.stack([v.normal for v in nodes])
    if means is not None:b[i[:,:4]]=np.array([v.scale_column for v in nodes])*np.array(means)[:,None]
    H=np.array([p[0]for p in pairs]);g=np.array([p[1] for p in pairs])
    j=7*np.arange(n-1)[:,None]+np.arange(14)
    # Left and right blocks overlap. Accumulate their diagonal separately.
    for sl in (slice(0,7),slice(7,14)):
        k=j[:,sl]
        A[k[:,:,None],k[:,None,:]]+=H[:,sl,sl]
        A[k,-9:]+=H[:,sl,14:]
        b[k]+=g[:,sl]
    A[j[:,:7,None],j[:,None,7:]]+=H[:,:7,7:14]
    A[j[:,7:,None],j[:,None,:7]]+=H[:,7:14,:7]
    A[-9:,:-9]=A[:-9,-9:].T
    A[-9:,-9:]+=H[:,14:,14:].sum(0)
    b[-9:]+=g[:,14:].sum(0)
    return A,b

class Window:
    def __init__(self,edges,weights,poses,up,forward,spec):
        self.spec=spec
        self.edges=edges
        self.widths=np.diff(edges)
        self.mid=edges[:-1]+.5*self.widths
        self.idx={x:i for i,x in enumerate(self.mid)}
        self.weights=weights
        self.edge={}
        self.trace=[]
        self.up=up[1::2]
        self.forward=Rotation.from_quat(poses[1::2,4:]).apply(forward)
        self.lateral=unit(np.cross(self.up,self.forward))
        self.fwd=unit(np.cross(self.lateral,self.up))
        q=Rotation.from_quat(poses[::2,4:])
        self.yaw=np.sum((q[1:]*q[:-1].inv()).as_rotvec()*self.up,axis=1)/self.widths
        self.times=[]
    def inertial(self,A,b,nodes,idx):
        n=len(nodes)
        if self.spec.accel=='ind':return
        for left,right in zip(nodes,list(nodes)[1:]):
            if right.time not in self.edge:self.edge[right.time]=pair(left,right)
        z=[self.edge[l.time]for l in list(nodes)[1:]]
        L=np.zeros((n-1,3,len(b)))
        j=np.arange(n-1)
        ix=7*j[:,None]+np.arange(14)
        JJ=np.stack([m.J[3:]for m in z])
        L[j[:,None],:,ix]=JJ[:,:,:14].transpose(0,2,1)
        L[:,:,-9:]=JJ[:,:,14:]
        y=np.stack([m.y[3:]for m in z])
        w=np.sqrt(self.weights[idx[1:],3])
        C=tri(self.widths[idx])
        factor=1.5 if self.spec.accel in ('physical','diag') else 1.
        if self.spec.accel=='diag':C=np.eye(n-1)
        D=(factor*inverse(C)-np.eye(n-1))*np.outer(w,w)
        X=L.reshape(-1,len(b))
        A+=np.einsum('ji,jk->ik',X,np.einsum('ij,jkl->ikl',D,L).reshape(X.shape),optimize=False)
        b+=np.einsum('iax,ij,ja->x',L,D,y)
    def visual(self,A,nodes,idx):
        n=len(nodes)
        if not self.spec.endpoint and not self.spec.share:return
        v=np.stack([l.velocity for l in nodes])
        C=np.eye(n)
        if self.spec.endpoint:
            off=np.diag(np.full(n-1,-.5*self.spec.endpoint),1)
            C+=off+off.T
        if self.spec.share:
            T=self.mid[idx]
            C=(1-self.spec.share)*C+self.spec.share*np.exp(-abs(T[:,None]-T[None,:])/self.spec.tau)
        D=inverse(C)-np.eye(n)
        M=np.empty((n,3,7));M[:,:,:3]=skew(v);M[:,:,3]=-v;M[:,:,4:]=np.eye(3)
        M/=np.sqrt(.02**2+.002**2*np.sum(v*v,axis=1))[:,None,None]
        A[:-9,:-9]+=np.einsum('iak,ij,jal->ikjl',M,D,M).reshape(n*7,n*7)
    def nonholonomic(self,A,b,nodes,idx):
        n=len(nodes);u=self.lateral[idx];v=np.stack([l.velocity for l in nodes])
        f=np.sum(self.fwd[idx]*v,axis=1)
        d=np.sum(u*v,axis=1)
        F=np.column_stack([f,self.yaw[idx]])
        # Small yaw misalignment and effective forward lever are shared uncertain
        # parameters integrated out via their 2D Schur complement.
        P=np.diag([np.deg2rad(10.)**2,1.5**2])
        M=np.zeros((n,len(b)))
        rows=np.arange(n)
        M[rows[:,None],7*rows[:,None]+np.arange(3)]=np.cross(u,v)
        M[rows[:,None],7*rows[:,None]+4+np.arange(3)]=u
        noise=(.02**2+(.02*f)**2)*self.spec.ngain**2
        # Integrate common nuisance parameters, using Student-like slip weights.
        normal=np.einsum('ij,ik,i->jk',F,F,1./noise)+inverse(P)
        est=np.linalg.solve(normal,np.einsum('ij,i->j',F,d/noise))
        res=d-np.einsum('ij,j->i',F,est)
        cov=np.diag(noise+res**2/4)+np.einsum('ij,jk,lk->il',F,P,F)
        W=inverse(cov)
        A+=np.einsum('ij,ik->jk',M,np.einsum('ij,jk->ik',W,M))
        b-=np.einsum('ij,ik,k->j',M,W,d)
    def __call__(self,nodes,pairs,means=None):
        idx=np.array([self.idx[l.time]for l in nodes])
        A,b=assemble(nodes,pairs,means)
        self.inertial(A,b,nodes,idx)
        self.visual(A,nodes,idx)
        if self.spec.nhc:self.nonholonomic(A,b,nodes,idx)
        x=cho_solve(cho_factor(A,check_finite=False),b,check_finite=False)
        self.trace.append(np.r_[nodes[-1].time,x[-16:]])
        return x[:-9].reshape(-1,7)
    def install(self):
        return patch.object(vw,'_solve',self)
