"""One stereo prior per source; two-dimensional latent random walk in image pixels."""
from experiment import *
from scipy import sparse
from scipy.sparse.linalg import spsolve
def history(ids,age):
    """Sparse differences and block indices, also handles missing measurements."""
    p=np.lexsort((age,ids));order=np.argsort(p)
    u,cnt=np.unique(ids,return_counts=True)
    split=np.r_[0,np.cumsum(cnt)[:-1]]
    previous=np.arange(len(ids))-1
    previous[split]=-1
    take=previous>=0
    dt=np.diff(np.r_[0,age[p]])
    dt[split]=age[p[split]]
    assert np.min(dt)>0
    D=sparse.eye(len(ids),format='csr')-sparse.csr_matrix((np.ones(take.sum()),(p[take],p[previous[take]])),shape=(len(ids),len(ids)))
    D=sparse.diags(1/np.sqrt(dt[order]))@D
    blocks=[]
    for size in np.unique(cnt):
        groups=split[cnt==size]
        ix=p[groups[:,None]+np.arange(size)]
        tt=age[ix]
        blocks.append((ix,np.minimum(tt[:,None,:],tt[:,:,None])))
    return D,blocks
def marginal(blocks,weight,Z,scale):
    """Eliminate b in the local quadratic approximation. Returns precision on the image residual."""
    rows=[];cols=[];vals=[]
    for idx,tt in blocks:
        z=Z[idx];m=idx.shape[1];t=np.arange(m)
        mat=(scale**2)*tt*z[:,None,:]*z[:,:,None]
        mat[:,t,t]+=1/weight[idx]
        W=np.linalg.inv(mat)
        rows.append(np.repeat(idx,m,axis=1).ravel())
        cols.append(np.tile(idx,(1,m)).ravel())
        vals.append(W.ravel())
    return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(Z),len(Z)))
def joint(i,j,ix,x,y,gyro,rho,f,fxB,w,init,ids,age,scale,sigma=.5,loops=650):
    n=len(init);ne=len(i);m=len(ix)
    _,first,tr=np.unique(ids,return_index=True,return_inverse=True)
    tr=tr.ravel();d=rho[first]*fxB
    np.testing.assert_allclose(d[tr],rho*fxB)
    D,blocks=history(ids,age)
    P=sparse.csr_matrix((np.tile([-1.,1.],ne),(np.repeat(np.arange(ne),2),np.c_[i,j].ravel())),shape=(ne,n))
    P=sparse.kron(P[:,1:],sparse.eye(3),format='csr')
    C=gyro[j].inv().as_matrix()[ix]/fxB
    rowidx=np.arange(m+1)*3;cols=(3*ix[:,None]+np.arange(3)).ravel()
    def cost(p,delta,b):
        motion=np.einsum('ijk,ik->ij',C,(p[i]-p[j])[ix])
        X=x+motion*(d+delta)[tr,None]
        r0=(X[:,:2]-X[:,2:]*y[:,:2])*f
        r=r0+X[:,2:]*b
        sq=dot(r,r)
        walk=D@b
        objective=np.sum(w*np.log1p(sq))+np.sum(delta**2)/sigma**2+np.sum(walk*walk)/scale**2
        return float(objective),sq,X[:,2],r0,motion
    pos=init.copy();delta=np.zeros_like(d);bias=np.zeros((m,2))
    state=cost(pos,delta,bias);initial=state[0]
    for k in range(loops):
        obj,sq,Z,r0,motion=state
        wt=w/(1+sq)
        W=marginal(blocks,wt,Z,scale)
        ycorr=y[:,:2]-bias/f
        J=(C[:,:2]-C[:,2:]*ycorr[:,:,None])*f[None,:,None]
        z=(motion[:,:2]-motion[:,2:]*ycorr)*f
        JP=J*(d+delta)[tr,None,None]
        diag=np.full(len(d),1/sigma**2);rhs=-delta/sigma**2
        A=0;V=0;bb=0
        for axis in (0,1):
            H=sparse.csr_matrix((JP[:,axis,:].ravel(),cols,rowidx),shape=(m,ne*3))@P
            WH=W@H
            wc=W@r0[:,axis]
            A=A+H.T@WH
            bb=bb+H.T@wc
            u=z[:,axis]
            diag+=np.bincount(tr,weights=u*(W@u))
            rhs-=np.bincount(tr,weights=u*wc)
            U=sparse.csr_matrix((u,(tr,np.arange(m))),shape=(len(d),m))
            V=V-U@WH
        inv=1/diag
        for _ in range(5):
            v=spsolve(A-V.T@(sparse.diags(inv)@V),bb-V.T@(inv*rhs))
            dd=inv*(rhs-V@v)
            active=(d+delta<=.0100001)&(dd<0)
            if not active.any():break
            inv[active]=0.
        dp=np.vstack([np.zeros(3),v.reshape(-1,3)])
        resid=r0-np.einsum('ijk,ik->ij',JP,(dp[j]-dp[i])[ix])+z*dd[tr,None]
        # Q is the marginal covariance of b in the random-walk prior.
        u=Z[:,None]*(W@resid)
        new_b=np.empty_like(bias)
        for indices,tt in blocks:
            new_b[indices]=-scale**2*np.einsum('nij,njk->nik',tt,u[indices])
        db=new_b-bias
        rate=1.
        while True:
            newdelta=np.maximum(.01-d,delta+rate*dd)
            new=cost(pos+dp*rate,newdelta,bias+rate*db)
            if new[0]<=obj+1.e-9 or rate<1.e-6:break
            rate*=.5
        assert new[0]<=obj+1.e-6
        move=max(norm(dp).max()*rate,np.max(abs(newdelta-delta)),np.abs(db).max()*rate)
        pos+=dp*rate;bias+=db*rate;delta=newdelta;state=new
        if move<1.e-5:break
    return pos,d+delta,bias,dict(it=k+1,step=move,initial=initial,cost=state[0],clamped=np.mean(d+delta<.0100001),median_bias=np.median(norm(bias)))
