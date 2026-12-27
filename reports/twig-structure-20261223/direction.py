"""Extra KLT tracks constrain epipolar direction only, with depth eliminated."""
import numpy as np
class Direction:
    def __init__(self,C,idx,rays,target,focus,edge_weights):
        self.idx=idx
        self.C=C
        self.n=len(edge_weights)
        self.A=(rays[:,2:,None]*C[idx,:2]-rays[:,:2,None]*C[idx,2:])*focus[None,:,None]
        self.flow=(target[:,:2]-rays[:,:2]/rays[:,2:])*focus
        counts=np.bincount(idx,minlength=self.n)
        self.weight=edge_weights[idx]/counts[idx]
    def residual(self,translation):
        h=np.einsum('nij,nj->ni',self.A,translation[self.idx])
        mag=np.maximum(1.e-12,np.linalg.norm(h,axis=1))
        u=h/mag[:,None]
        n=u[:,::-1]*[1,-1]
        r=np.sum(n*self.flow,axis=1)
        return r,(u,n,mag)
    def cost(self,translation):
        r,_=self.residual(translation)
        return np.sum(self.weight*np.log1p(r**2))
    def linear(self,translation):
        r,(u,n,mag)=self.residual(translation)
        J=-np.einsum('ni,nij->nj',n,self.A)*(np.sum(u*self.flow,axis=1)/mag)[:,None]
        return r,J
    def terms(self,translation):
        r,J=self.linear(translation)
        w=self.weight/(1+r*r)
        def agg(a):return np.stack([np.bincount(self.idx,c,minlength=self.n)for c in a.T],axis=1)
        L=agg((J[:,:,None]*J[:,None,:]*w[:,None,None]).reshape(-1,9)).reshape(-1,3,3)
        return L,agg(-J*(w*r)[:,None])
