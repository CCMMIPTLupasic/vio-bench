from kstate import *
def check():
    rng=np.random.default_rng(42)
    for n in (1,3,17,60):
        dt=rng.uniform(.07,.20,n);t=np.cumsum(dt)
        y=rng.normal(size=n)
        w=rng.normal(size=n)*15
        A=rng.normal(size=(7,2,2))
        C=np.einsum('ijk,ilk->ijl',A,A)
        W,D,B,K,U,V,L=C
        P=np.kron(np.diag(.12/dt),W)+np.kron(np.ones((n,n)),B)+np.kron(np.outer(w,w),K)
        J=np.diff(np.eye(n+1),axis=0)*(.12/dt)[:,None]
        P+=np.kron(np.einsum("ij,kj->ik",J,J),D/2)
        for C0,tau in zip([U,V,L],[.5,4.,32.]):P+=np.kron(np.exp(-abs(t[:,None]-t[None,:])/tau),C0)
        E=np.kron(np.eye(n),np.array([[1.,-1.]]))
        a=np.ravel(np.column_stack([np.zeros(n),dt]))
        mask=rng.uniform(size=n)>.2
        a[1::2]*=mask
        E=E[mask]
        temp=np.einsum("ij,jk->ik",E,P)
        q=np.einsum("ij,j->i",temp,a)
        H=np.einsum("ij,kj->ik",temp,E)
        mean=q@np.linalg.solve(H,y[mask]);var=np.einsum("i,ij,j->",a,P,a)-q@np.linalg.solve(H,q)
        state=Posterior(C,False)
        for h,g,x,ok in zip(dt,w,y,mask):state.advance(h,g,x if ok else np.nan)
        np.testing.assert_allclose(state.x[-1],mean,atol=1.e-9)
        np.testing.assert_allclose(state.P[-1,-1],var,atol=1.e-9)
    print('Posterior matches dense conditioning, irregular times and dropouts.')
if __name__=='__main__':check()
