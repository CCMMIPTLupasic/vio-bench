"""Offline diagnostic only. Fixed orientation, fixed source inverse depth, unknown camera centers."""
from axes import geometry
from model import np,choices,read,save,fit
from ape_metric import align,rms,norm
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
def solve(i,j,n,ids,x,y,R,rho,f,w,scale=1.0,loops=1800):
    # Project (p_i - p_j) into camera j, apply inverse-depth form of reprojection.
    edges=len(i)
    row=np.arange(edges)
    D=sparse.csr_matrix((np.tile([-1.,1.],edges),(np.repeat(row,2),np.c_[i,j].ravel())),shape=(edges,n))
    D=sparse.kron(D[:,1:],sparse.eye(3),format='csr')
    C=R[j].inv().as_matrix()[ids]
    H=(C[:,:2]-C[:,2:]*y[:,:2,None])*f[None,:,None]*rho[:,None,None]
    r=(x[:,:2]-x[:,2:]*y[:,:2])*f
    outer=np.einsum('nji,njk->nik',H,H).reshape(len(x),9)
    b=np.einsum('nji,nj->ni',H,r)
    def add(a):
        return np.stack([np.bincount(ids,u,minlength=edges)for u in a.T],axis=1)
    weights=w
    prev=np.zeros((n,3))
    for k in range(loops):
        N=add(outer*weights[:,None]).reshape(-1,3,3)
        B=sparse.bsr_matrix((N,row,np.arange(edges+1)),shape=(3*edges,3*edges))
        v=spsolve(D.T@B@D,D.T@add(b*weights[:,None]).ravel())
        positions=np.vstack([np.zeros(3),v.reshape(-1,3)])
        step=norm(positions-prev).max()
        if step<1.e-5:break
        prev=positions
        residual=r-np.einsum('ijk,ik->ij',H,(positions[j]-positions[i])[ids])
        weights=w/(1+(residual**2).sum(axis=1)/scale**2)
    assert np.isfinite(positions).all()
    return positions,k+1,step

def setup(a):
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    keep=a['rho']>0
    count=np.bincount(ix[keep],minlength=len(i))
    ok=count>=3
    graph=sparse.csr_matrix((np.ones(ok.sum()),(i[ok],j[ok])),shape=(len(t),len(t)))
    _,cc=connected_components(graph,directed=False)
    subset=cc==np.bincount(cc).argmax()
    ok&=subset[i]&subset[j]
    keep&=ok[ix]
    ix=(np.cumsum(ok)-1)[ix[keep]]
    vs=np.cumsum(subset)-1
    print('poses',sum(subset),len(t),'edges',sum(ok),len(ok),'points',keep.sum(),len(keep))
    return keep,ix,vs[i[ok]],vs[j[ok]],t[subset],rays,gyro[subset],rgb[subset],p[subset],f

def main():
    model=fit(read('ct3'));rows=[];paths={}
    for key in ['pathA','pathB']:
        a=read(key)
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup(a)
        paths[key+'_t']=t;paths[key+'_gt']=p
        for rotname,rot in [('gyro',gyro),('truth',rgb)]:
            x=(rot[j].inv()*rot[i])[ix].apply(rays(a['src'][keep]))
            for name,xy,w in choices(a,model):
                pos,it,step=solve(i,j,len(t),ix,x,rays(xy[keep]),rot,a['rho'][keep],f,w[keep])
                aligned=align(pos,p)
                err=aligned-p
                paths[key+'_'+rotname+'_'+name]=aligned
                if name=='latest':ref=rms(err)
                u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
                rows.append(dict(key=key,rotation=rotname,method=name,N=int(keep.sum()),poses=len(t),t_start=t[0],t_end=t[-1],length=norm(np.diff(p,axis=0)).sum(),ape=rms(err),delta=rms(err)-ref,p95=np.percentile(norm(err),95),rpe2=rms(err[u]-err[v]),iterations=it,maxstep=step))
                print(key,rotname,name,round(rms(err),5),it,'%.2g'%step,flush=True)
    save('trajectory',rows);np.savez_compressed('trajectories',**paths)
if __name__=='__main__':main()
