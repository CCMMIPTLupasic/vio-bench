"""One stereo prior per track. Robust (Cauchy) pixel likelihood, Gaussian disparity prior."""
from uncertain import *
def joint(i,j,ix,x,y,gyro,rho,f,fxB,w,init,ids,sigma=.5,loops=1000,whiten=None,estimated=None,repeat=None,normalize=True,duplicate=False,prior_weight=None,direction=None):
    n=len(init);ne=len(i);row=np.arange(ne)
    C=gyro[j].inv().as_matrix()[ix]
    J=(C[:,:2]-C[:,2:]*y[:,:2,None])*f[None,:,None]/fxB
    obs=(x[:,:2]-x[:,2:]*y[:,:2])*f
    if whiten is not None:
        J=np.einsum("nij,njk->nik",whiten,J)
        obs=np.einsum("nij,nj->ni",whiten,obs)
    _,first,tr=np.unique(ids,return_index=True,return_inverse=True)
    tr=tr.ravel();d=rho[first]*fxB
    np.testing.assert_allclose(d[tr],rho*fxB)
    strength=np.ones(len(d)) if prior_weight is None else prior_weight[first]
    original=len(tr)
    if repeat is not None:
        # Encode scalar disparity observations as separate 2D blocks padded with zero.
        have=np.flatnonzero(repeat>0)
        dt=repeat[have]
        D=np.zeros((len(have),2,3))
        D[:,0]=C[have,2]*dt[:,None]/(fxB*sigma)
        reference=dt*x[have,2]
        if duplicate:
            D[:]=0
            reference=rho[have]*fxB
        J=np.concatenate([J,D])
        obs=np.vstack([obs,np.c_[reference/sigma,np.zeros(len(dt))]])
        coeff=np.ones(len(dt))
        if normalize:coeff/=np.bincount(tr[have])[tr[have]]
        if prior_weight is not None:coeff*=np.where(strength[tr[have]]>0,strength[tr[have]],1.)
        w=np.r_[w,coeff];ix=np.r_[ix,ix[have]];tr=np.r_[tr,tr[have]]
    P=sparse.csr_matrix((np.tile([-1.,1.],ne),(np.repeat(row,2),np.c_[i,j].ravel())),shape=(ne,n))
    P=sparse.kron(P[:,1:],sparse.eye(3),format='csr')
    def aggregate(a):return np.stack([np.bincount(ix,c,minlength=ne)for c in a.T],axis=1)
    def cost(p,delta):
        z=np.einsum('ijk,ik->ij',J,(p[j]-p[i])[ix])
        if repeat is not None:z[original:,0]+=1/sigma
        r=obs-z*(d+delta)[tr,None]
        loss=dot(r,r)
        extra=0 if direction is None else direction.cost(p[j]-p[i])
        return float(extra+np.sum(w*np.log1p(loss))+np.sum(strength*delta**2)/sigma**2),loss,z,r
    pos=init.copy();delta=np.zeros_like(d);st=cost(pos,delta);initial=st[0]
    rowid=np.repeat(tr,3);colid=(3*ix[:,None]+np.arange(3)).ravel()
    JJ=np.einsum('nji,njk->nik',J,J).reshape(-1,9)
    for k in range(loops):
        obj,loss,z,r=st
        weight=w/(1+loss);d1=(d+delta)[tr]
        A=aggregate(JJ*(weight*d1*d1)[:,None]).reshape(-1,3,3)
        if direction is not None:
            L,b=direction.terms(pos[j]-pos[i])
            A+=L
        B=sparse.bsr_matrix((A,row,np.arange(ne+1)),shape=(3*ne,3*ne))
        h=np.einsum('nji,nj,n->ni',J,z,weight*d1)
        V=sparse.csr_matrix((h.ravel(),(rowid,colid)),shape=(len(d),3*ne))@P
        diag=np.bincount(tr,weights=weight*dot(z,z))+strength/sigma**2
        rhs=np.bincount(tr,weights=weight*dot(r,z))-strength*delta/sigma**2
        bb=P.T@aggregate(np.einsum('nji,nj,n->ni',J,r,weight*d1)).ravel()
        if direction is not None:bb+=P.T@b.ravel()
        A=P.T@B@P
        inv=1/diag
        for _ in range(4):
            v=spsolve(A-V.T@(sparse.diags(inv)@V),bb-V.T@(inv*rhs))
            dd=inv*(rhs-V@v)
            active=(d+delta<=.0100001)&(dd<0)
            if not active.any():break
            inv[active]=0.
        step=np.vstack([np.zeros(3),v.reshape(-1,3)])
        rate=1.
        while True:
            newdelta=np.maximum(.01-d,delta+rate*dd)
            new=cost(pos+step*rate,newdelta)
            if new[0]<=obj+1.e-9 or rate<1.e-6:break
            rate*=.5
        assert new[0]<=obj+1.e-6
        move=max(norm(step).max()*rate,np.max(abs(newdelta-delta)))
        pos+=step*rate;delta=newdelta;st=new
        if move<1.e-5:break
    if estimated is not None:estimated[:]=(d+delta)[tr[:original]]
    return pos,dict(disparities=len(d),it=k+1,step=move,initial=initial,cost=st[0],median_dd=np.median(delta),rms_dd=np.mean(delta**2)**.5,clamped=np.mean(d+delta<.0100001))
