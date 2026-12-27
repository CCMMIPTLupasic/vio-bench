"""Estimate effective Z scatter from temporal correspondences. No metric truth required."""
from collections import deque
import numpy as np


def residuals(A,B,z,h,K):
    """Split depth-supported temporal matches into independent fit and validation points."""
    X=(A-K[:2,2])/np.diag(K)[:2]
    Y=(B-K[:2,2])/np.diag(K)[:2]
    P=np.c_[X,np.ones(len(X))]*z[:,None]
    Q=np.c_[Y,np.ones(len(Y))]*h[:,None]
    if len(P)<30:return np.empty((0,2))
    train=np.arange(len(P))%2==0
    c=P[train];v=Q[train];w=np.ones(len(c))
    for _ in range(4):
        w/=w.sum()
        a=w@c;b=w@v
        U,_,V=np.linalg.svd((c-a).T@(w[:,None]*(v-b)))
        U[:,-1]*=np.sign(np.linalg.det(U@V))
        F=U@V;offset=b-a@F
        error=np.linalg.norm(c@F+offset-v,axis=1)
        w=1/((.01+.005*z[train]**2)**2+error**2)
    test=~train
    return np.c_[z[test],(P[test]@F+offset-Q[test])[:,2]]


class DepthScatter:
    def __init__(self):
        self.items=deque(maxlen=80)
        self.n=0
        self.params=None

    def add(self,errors):
        if len(errors)<15:return
        self.items.append(errors)
        self.n+=1
        if self.n<10 or self.n%10:return
        z,r=np.concatenate(list(self.items)).T
        x=[];y=[]
        for lo,hi in zip((.3,1.,1.5,2.,2.5,3.,4.,5.,6.,8.),(1.,1.5,2.,2.5,3.,4.,5.,6.,8.,10.)):
            w=(z>=lo)&(z<hi)
            if w.sum()<50:continue
            x.append(np.median(z[w]))
            y.append(np.percentile(abs(r[w]),68.27)/np.sqrt(2.))
        if len(x)<4 or x[-1]<1.8*x[0]:return
        x,y=np.array(x),np.maximum(y,1.e-4)
        # Find a^2, c^2 by robust least squares on relative variances.
        A=np.c_[np.ones_like(x),x**4]/y[:,None]**2
        w=np.ones(len(y))
        for _ in range(4):
            params=np.linalg.lstsq(A*w[:,None],w,rcond=None)[0]
            w=1./np.hypot(1.,(A@params-1.)/.5)
        a,c=np.sqrt(np.maximum(0.,params))
        if not (a>0 or c>0):return
        self.params=(float(np.clip(a,.001,.1)),float(np.clip(c,.0001,.05)))


def z_sigma(z,params):
    if params is None:return .03+.02*z
    return np.hypot(params[0],params[1]*z*z)
