from inputs import *
def process(n):
    a=obs(n);t=a['t'];K=a['K'];T=a['T'];C=R.from_matrix(T[:3,:3]);f=K.diagonal()[:2];c=K[:2,2]
    p,q,valid=truth(a,t);p=p+q.apply(T[:3,3]);q=q*C
    groups=np.split(a['rows'],a['cut'][:-1])
    out=[];counts=[];im=frame(n,0)
    for i in range(len(t)-1):
        after=frame(n,i+1)
        g=groups[i//2];j=i%2;z=g[(g[:,0]==j)&(g[:,1]==j+1)].astype(float)
        if not len(z):im=after;continue
        u=z[:,2:4];v=z[:,4:6];rho=z[:,6]
        v1,back,photo,ok=track(im,after,u)
        match=ok&(norm(v1-v)<.01)
        counts.append([len(u),match.sum()])
        back[~match]=np.nan;photo[~match]=np.nan
        # Camera i -> camera i+1. The line through the two projections is independent of depth.
        B=q[i+1].inv()*q[i];r=q[i+1].inv().apply(p[i]-p[i+1])
        x=B.apply(np.column_stack([(u-c)/f,np.ones(len(u))]))
        d=x+rho[:,None]*r
        pred=c+f*d[:,:2]/d[:,2,None]
        pinf=c+f*x[:,:2]/x[:,2,None]
        motion=pred-pinf;par=norm(motion)
        direction=motion/np.maximum(par[:,None],1.e-10)
        across=np.column_stack([-direction[:,1],direction[:,0]])
        e=v-pred
        signed=dot(e,across);along=dot(e,direction)
        used=(par>1)&(d[:,2]>.1)&(x[:,2]>.1)&(norm(r)>.02)&valid[i]&valid[i+1]
        # Independent check of point to line distance.
        line=np.cross(r,x)@np.linalg.inv(K)
        err=dot(line,np.c_[v,np.ones(len(v))])/np.maximum(norm(line[:,:2]),1e-12)
        np.testing.assert_allclose(abs(err[used]),abs(signed[used]),atol=1.e-5)
        out.append(np.column_stack([np.full(len(u),i),u,v,rho,back,photo,par,signed,along,used.astype(float),match.astype(float),pred]))
        im=after
    z=np.vstack(out).astype('float32');m=z[:,11]>0
    np.savez_compressed('pixels/'+n+'.npz',a=z,t=t-t[0])
    x,y=np.sum(counts,axis=0)
    print(n,x,y,m.sum(),np.round(np.percentile(abs(z[m,9]),[50,90,99]),3),flush=True)
if __name__=='__main__':
    for n in GT:
        if not Path('pixels/'+n+'.npz').exists():process(n)
