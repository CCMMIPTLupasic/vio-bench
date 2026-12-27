"""One global additive disparity parameter inside a TWIG window. Prediction minus observation Jacobians."""
import torch

def schur_column(S,y,E,Q,w,pose_cross,depth_cross,diagonal,rhs):
    """Eliminate depths first and then one scalar. Q is the diagonal inverse depth Hessian."""
    n=S.shape[1]
    ec=E[0,:,:,:,0].transpose(1,2).reshape(6*n,-1)
    q=Q.reshape(-1)
    u=depth_cross.reshape(-1)
    a=pose_cross.reshape(-1)-ec@(q*u)
    h=diagonal-(q*u)@u
    g=rhs-(q*u)@w.reshape(-1)
    H=S[0].permute(0,2,1,3).reshape(n*6,n*6)
    H=H-torch.outer(a,a)/h
    return H.reshape(n,6,n,6).transpose(1,2)[None],(y.flatten()-a*(g/h)).reshape_as(y),a,h,g

def columns(model,fb,r,A,B,Z,W,ii,jj,kk,n,birth_weight,birth_residual):
    """d = fB * rho - b. The birth row is [+1,-1/fB] in (rho,b)."""
    j=-model.M[:,:,2]*model.depth_support[:,None]/fb
    left=W[0,:,:,0]*j
    u=-birth_weight/fb
    u=u.index_add(0,kk,(left*Z[0,:,:,0]).sum(1))
    v=A.new_zeros(n+1,6)
    for ids,J in ((ii,A),(jj,B)):
        v.index_add_(0,(ids+1).clamp_min(0),(left[:,None,:]@J[0])[:,0,:])
    h=(left*j).sum()+birth_weight.sum()/fb**2
    g=(left*r[0,:,:,0]).sum()-(birth_weight*birth_residual).sum()/fb
    return v[1:],u,h,g

class JointOffset:
    def __init__(self,model,fb,log,precision=10.,initial=0.,limit=4.):
        self.model=model
        self.fb=fb
        self.b=initial
        self.log=log
        self.limit=limit
        self.precision=precision
        self.center=self.b
        self.frame=-1
        self.energy=model.energy
        model.energy=self.trial

    def begin(self):
        m=self.model
        frame=int(m.slam.counter)
        if self.frame!=frame:
            self.frame=frame
            self.center=self.b
        # The base frontend refreshes the raw map on each CT3 revision.
        m._measurements()
        if getattr(self,'version',None)!=m.data_version:
            self.raw=m.rho
            self.version=m.data_version
        m.rho=self.raw+self.b/self.fb

    def reduce(self,S,y,E,Q,w,r,A,B,Z,W,ii,jj,kk,n,dw,d):
        m=self.model
        v,u,h,g=columns(m,self.fb,r,A,B,Z,W,ii,jj,kk,n,dw,m.birth_prior-d)
        lam=self.precision
        R,t,self.a,self.h,self.g=schur_column(S,y,E,Q,w,v,u,h+lam,g+lam*(self.center-self.b))
        self.u=u.view_as(w)
        return R,t

    def step(self,dx,alpha):
        a=self.a
        delta=torch.as_tensor(dx,device=a.device,dtype=a.dtype).reshape(-1)
        return (alpha*self.g-a@delta)/self.h

    def trial(self,alpha,dx):
        m=self.model
        raw=m.rho; prior=m.birth_prior;state=m.state
        db=self.step(dx,1.)
        b=self.b+alpha*float(db)
        if not abs(b)<=self.limit or not float(self.h)>0:return float('inf')
        try:
            m.rho=raw+db*(alpha/self.fb)
            m.birth_prior=prior+db*(alpha/self.fb)
            m.state=(*state[:-1],state[-1]-self.u*db)
            return self.energy(alpha,dx)+.5*self.precision*(b-self.center)**2
        finally:
            m.state=state;m.rho=raw;m.birth_prior=prior

    def accept(self,dx,alpha,w):
        db=self.step(dx,alpha)
        self.b+=float(db)
        if not abs(self.b)<=self.limit+1.e-4:raise ArithmeticError('Unbounded disparity correction')
        self.log.write(f'{self.frame} {self.b:.9f} {alpha} {float(self.h):.6g} {float(db):.7g}\n')
        return alpha*w-self.u*db
