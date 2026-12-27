"""Exploratory errors-in-variables diagnostic. Fixed gyro. Profile one disparity nuisance per correspondence."""
from experiment import *
from scipy import sparse
from scipy.sparse.linalg import spsolve
def optimize(i,j,ix,x,y,gyro,rho,f,fxB,w,init,sigma=.5,loops=200):
    n=len(init);ne=len(i);row=np.arange(ne)
    C=gyro[j].inv().as_matrix()[ix]
    J=(C[:,:2]-C[:,2:]*y[:,:2,None])*f[None,:,None]/fxB
    obs=(x[:,:2]-x[:,2:]*y[:,:2])*f
    d=rho*fxB
    P=sparse.csr_matrix((np.tile([-1.,1.],ne),(np.repeat(row,2),np.c_[i,j].ravel())),shape=(ne,n))
    P=sparse.kron(P[:,1:],sparse.eye(3),format='csr')
    def aggregate(a):return np.stack([np.bincount(ix,c,minlength=ne)for c in a.T],axis=1)
    def cost(p):
        z=np.einsum('ijk,ik->ij',J,(p[j]-p[i])[ix])
        r=obs-z*d[:,None]
        factor=sigma**2/(1+sigma**2*dot(z,z))
        delta=np.maximum(.01-d,factor*dot(z,r))
        residual=r-z*delta[:,None]
        loss=dot(residual,residual)+(delta/sigma)**2
        return float(np.sum(w*np.log1p(loss))),loss,z,factor,delta,residual
    pos=init.copy();st=cost(pos);initial=st[0]
    for k in range(loops):
        obj,loss,z,factor,delta,residual=st
        weight=w/(1+loss)
        Jp=J*(d+delta)[:,None,None]
        rhs=np.einsum('nji,nj->ni',Jp,residual)
        h=np.einsum('nji,nj->ni',Jp,z)
        A=np.einsum('nji,njk->nik',Jp,Jp)-np.einsum('ni,nj,n->nij',h,h,factor*((d+delta)>.0100001))
        blocks=aggregate(A.reshape(-1,9)*weight[:,None]).reshape(-1,3,3)
        B=sparse.bsr_matrix((blocks,row,np.arange(ne+1)),shape=(3*ne,3*ne))
        v=spsolve(P.T@B@P,P.T@aggregate(rhs*weight[:,None]).ravel())
        step=np.vstack([np.zeros(3),v.reshape(-1,3)])
        rate=1.
        while True:
            new=cost(pos+step*rate)
            if new[0]<=obj+1.e-9 or rate<1.e-6:break
            rate*=.5
        assert new[0]<=obj+1.e-7
        pos+=step*rate;st=new
        move=norm(step).max()*rate
        if move<1.e-5:break
    return pos,dict(it=k+1,step=move,initial=initial,cost=st[0],median_dd=np.median(st[4]),rms_dd=np.mean(st[4]**2)**.5,clamped=np.mean(d+st[4]<.0100001))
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
    for key,v,z,sigma in [('depth',w,y,.5),('depth_lag',w*lag,y,.5),('depth_shift',w,y-signed[:,None]*normal,.5),
                        ('narrow',w,y,.25),('wide',w,y,1.)]:
        q,info=optimize(i,j,ix,x,rays(z),gyro,rho,f,float(a['fxB']),v,init,sigma)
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
        rows+=run_uncertain(n);save('uncertain',rows)
