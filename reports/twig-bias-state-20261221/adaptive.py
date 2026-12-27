"""Empirical Bayes update of two effective noise scales in the TWIG velocity window."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.transform import Rotation
from collections import deque
from native import velocity_window as vw
from native.velocity_window import _skew
from dataclasses import dataclass

@dataclass
class Edge:
    J: np.ndarray
    y: np.ndarray
    dt: float
    fixed: object=None
    def freeze(self,ell):
        W=self.J.T*np.repeat(np.exp(-ell),3)
        self.fixed=vw._mul(W,self.J),vw._mv(W,self.y)

def pair(left,right):
    dt = right.time - left.time
    a, b = left.rotation, right.rotation
    mid = (a * Rotation.from_rotvec(.5 * (a.inv() * b).as_rotvec())).as_matrix()
    rate = (a * left.gyro.inv() * right.gyro * b.inv()).as_rotvec()
    change = right.force_mean - left.force_mean
    # [x_left, x_right, up, accel_bias, gyro_bias]
    J = np.zeros((6, 23))
    J[:3, :3] = -np.eye(3)
    J[:3, 7:10] = np.eye(3)
    J[:3, 20:] = mid * dt
    J[3:, :3] = J[3:, 7:10] = .5 * _skew(change)
    J[3:, 4:7] = -np.eye(3)
    J[3:, 11:14] = np.eye(3)
    J[3:, 14:17] = np.eye(3) * dt
    J[3:, 17:20] = mid * dt
    target = np.concatenate((rate, change - (right.velocity - left.velocity)))
    # Strict KLT uses no ScaleEvidence constraint between nodes.
    assert left.scale is None and right.scale is None and dt>0
    sd=np.repeat([.0015,.12*np.sqrt(dt)],3)
    return Edge(J/sd[:,None],target/sd,dt)

def system(nodes,pairs,means,m):
    """Condition on the individual node terms and frozen pairs before this block."""
    n=len(nodes); size=7*n+9
    A=np.zeros((size,size));b=np.zeros(size)
    A[-9:,-9:]=vw._SHARED
    for i,node in enumerate(nodes):
        idx=7*i
        A[idx:idx+7,idx:idx+7]=node.normal
        if means is not None:b[idx:idx+4]=node.scale_column*means[i]
    J=np.zeros((m,6,size));y=np.empty((m,6))
    for i,p in enumerate(pairs):
        j=i-(n-1-m)
        sl=slice(7*i,7*i+14)
        if j<0:
            H,g=p.fixed
            A[sl,sl]+=H[:14,:14];A[sl,-9:]+=H[:14,14:]
            A[-9:,sl]+=H[14:,:14];A[-9:,-9:]+=H[14:,14:]
            b[sl]+=g[:14];b[-9:]+=g[14:]
        else:
            J[j,:,sl]=p.J[:,:14];J[j,:,-9:]=p.J[:,14:];y[j]=p.y
    return A,b,J.reshape(-1,size),y.ravel()

def conditional(A,b,J,y):
    # All cross covariances, including shared biases and gravity.
    z=cho_solve(cho_factor(A,check_finite=False),np.column_stack([b,J.T]),check_finite=False)
    mu=z[:,0];D=z[:,1:]
    S=vw._mul(J,D)
    return mu,D,(S+S.T)*.5,y-vw._mv(J,mu)

def marginal(S,r,ell):
    V=np.tile(np.repeat(np.exp(ell),3),len(r)//6)
    H=S.copy();H.flat[::len(r)+1]+=V
    F=cho_factor(H,lower=True,check_finite=False)
    u=cho_solve(F,r,check_finite=False)
    nll=np.log(np.diag(F[0])).sum()+.5*r.dot(u)
    return u,V,F,nll

BOUND=np.log(4.)
def update(S,r,prior,q,mask,trace=True,loops=6):
    """Coordinate EM on the same prefix, with one and only one prior term."""
    ell=prior.copy()
    for _ in range(loops):
        u,V,F,_=marginal(S,r,ell)
        # Posterior observation residual is V u. Its variance is V - V inv(S+V) V.
        expected=(V*u)**2
        if trace:
            inv=cho_solve(F,np.eye(len(r)),check_finite=False)
            expected+=np.maximum(0.,V-V**2*inv.diagonal())
        ss=expected.reshape(-1,2,3).sum((0,2))
        old=ell.copy()
        for _ in range(5):
            z=ss*np.exp(-ell)
            step=(.5*(len(r)//2-z)+(ell-prior)/q)/(.5*z+1./q)
            ell=np.clip(ell-step,-BOUND,BOUND)*mask
        if max(abs(ell-old))<1.e-5:break
    return ell

class Adaptive:
    def __init__(self,mode='rv',duration=.6,tau=3.,sd=.9,loops=6,constant=None):
        self.mode=mode;self.duration=duration;self.tau=tau;self.sd=sd;self.loops=loops
        self.mask=np.array([mode not in ('v','fixed'),mode not in ('r','fixed')],float)
        self.records=[];self.last=None;self.constant=constant
    def reset(self):
        self.elapsed=0.;self.prior=np.zeros(2);self.q=self.sd**2;self.history=deque()
        self.use=True;self.m=1;self.past=deque()
    def __call__(self,nodes,pairs,means=None):
        if len(pairs)==2 or self.last is not pairs[-2]:
            self.reset()
            self.elapsed=pairs[0].dt
            self.m=2
        else:self.m+=1
        self.last=pairs[-1]
        self.elapsed+=self.last.dt
        mu,D,S,r=conditional(*system(nodes,pairs,means,self.m))
        if self.constant is not None:
            self.prior=self.constant
            ell=self.prior
        elif self.mode=='fixed':ell=self.prior
        else:ell=update(S,r,self.prior,self.q,self.mask,self.mode!='raw',self.loops)
        used=ell
        if self.mode=='lag':used=self.prior
        if self.mode=='gate' and not self.use:used=np.zeros(2)
        prediction=self.prior
        if self.mode=='relative':
            if len(self.past)>=4:
                center=-np.log(np.mean([v for t,v in self.past],axis=0))
                used=np.clip(ell-center,-BOUND,BOUND)
                prediction=np.clip(self.prior-center,-BOUND,BOUND)
            else:used=prediction=np.zeros(2)
        if self.mode=='inflate':
            used=np.maximum(ell,0.)
            prediction=np.maximum(self.prior,0.)
        if self.mode=='gate' and not self.use:prediction=used
        u,V,F,nll=marginal(S,r,used)
        path=(mu+vw._mv(D,u))[:-9].reshape(-1,7)
        done=self.elapsed>=self.duration-1.e-5
        pred=zero=np.nan
        if done:
            pred=marginal(S,r,prediction)[-1]
            zero=marginal(S,r,np.zeros(2))[-1]
        self.records.append((nodes[-1].time,self.m,done,*used,*ell,*self.prior,pred,zero,self.use))
        if done:
            for edge in list(pairs)[-self.m:]:edge.freeze(used)
            phi=np.exp(-self.elapsed/self.tau)
            self.prior=phi*ell; self.q=self.sd**2*(1-phi**2)
            raw_pred=marginal(S,r,self.prior)[-1] if self.mode=='gate' else pred
            self.history.append((nodes[-1].time,zero-raw_pred))
            self.past.append((nodes[-1].time,np.exp(-ell)))
            while self.past[0][0]<nodes[-1].time-6.:self.past.popleft()
            while self.history[0][0]<nodes[-1].time-6.:self.history.popleft()
            self.use=len(self.history)>=4 and sum(v for t,v in self.history)>0
            self.m=0;self.elapsed=0.
        return path
