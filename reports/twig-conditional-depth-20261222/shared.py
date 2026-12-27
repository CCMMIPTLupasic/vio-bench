"""One stereo prior per track. Robust (Cauchy) pixel likelihood, Gaussian disparity prior."""
from uncertain import *
def joint(i,j,ix,x,y,gyro,rho,f,fxB,w,init,ids,sigma=.5,loops=1000,whiten=None,estimated=None):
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
    P=sparse.csr_matrix((np.tile([-1.,1.],ne),(np.repeat(row,2),np.c_[i,j].ravel())),shape=(ne,n))
    P=sparse.kron(P[:,1:],sparse.eye(3),format='csr')
    def aggregate(a):return np.stack([np.bincount(ix,c,minlength=ne)for c in a.T],axis=1)
    def cost(p,delta):
        z=np.einsum('ijk,ik->ij',J,(p[j]-p[i])[ix])
        r=obs-z*(d+delta)[tr,None]
        loss=dot(r,r)
        return float(np.sum(w*np.log1p(loss))+np.sum(delta**2)/sigma**2),loss,z,r
    pos=init.copy();delta=np.zeros_like(d);st=cost(pos,delta);initial=st[0]
    rowid=np.repeat(tr,3);colid=(3*ix[:,None]+np.arange(3)).ravel()
    JJ=np.einsum('nji,njk->nik',J,J).reshape(-1,9)
    for k in range(loops):
        obj,loss,z,r=st
        weight=w/(1+loss);d1=(d+delta)[tr]
        A=aggregate(JJ*(weight*d1*d1)[:,None]).reshape(-1,3,3)
        B=sparse.bsr_matrix((A,row,np.arange(ne+1)),shape=(3*ne,3*ne))
        h=np.einsum('nji,nj,n->ni',J,z,weight*d1)
        V=sparse.csr_matrix((h.ravel(),(rowid,colid)),shape=(len(d),3*ne))@P
        diag=np.bincount(tr,weights=weight*dot(z,z))+1/sigma**2
        rhs=np.bincount(tr,weights=weight*dot(r,z))-delta/sigma**2
        bb=P.T@aggregate(np.einsum('nji,nj,n->ni',J,r,weight*d1)).ravel()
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
    if estimated is not None:estimated[:]=(d+delta)[tr]
    return pos,dict(disparities=len(d),it=k+1,step=move,initial=initial,cost=st[0],median_dd=np.median(delta),rms_dd=np.mean(delta**2)**.5,clamped=np.mean(d+delta<.0100001))
def run_uncertain(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    signed,normal,ok=[v[mask]for v in prior(a)]
    w=curve()[a['age'][mask]]
    lag=1/(1+(signed/2)**2)
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    rows=[]
    for key,v,z,sigma in [('shared',w,y,.5),('shared_lag',w*lag,y,.5),
                          ('shared_shift',w,y-signed[:,None]*normal,.5),
                          ('per_obs',w,y,.5),('shared_flat',np.ones_like(w),y,.5)]:
        q,info=joint(i,j,ix,x,rays(z),gyro,rho,f,float(a["fxB"]),v,init,a["id"][mask] if key!="per_obs" else np.arange(len(w)),sigma)
        delta=align(q,gt)-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        extent=norm(np.diff(q,axis=0)).sum()/norm(np.diff(gt,axis=0)).sum()
        cen=gt-gt.mean(0);pos=delta+cen
        k=np.sum(cen*pos)/np.sum(pos*pos)
        rows.append(dict(route=n,method=key,frames=len(clock),ape=rms(delta),rpe=rpe,scale=k,sim3=rms(k*pos-cen),length_ratio=extent,**info))
        print(n,key,round(rows[-1]['ape'],5),round(k,4),info['it'],flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=run_uncertain(n);save('shared',rows)
