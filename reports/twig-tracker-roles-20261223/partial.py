"""Sensitivity of space / time correlations to a shared geometric component."""
from selection import *
def task(n):
    w=Window(n);w.support(True);k=np.flatnonzero(w.valid)
    _,_,_,_,_,_,rgb,p,_,_,f=geometry(w.a)
    i,j=w.s[k],w.d[k]
    x=(rgb[j].inv()*rgb[i]).apply(w.rays(w.a['src'][k]))
    v=rgb[j].inv().apply(p[i]-p[j])
    normal=np.cross(v,x)
    length=norm(normal[:,:2]/f)
    valid=(norm(v)>.02)&(length>1e-8)&(x[:,2]>.1)
    groups=w.ix[k]
    lookup={(i,j):p for p,(i,j) in enumerate(zip(w.a['meta']['point_id'][k],w.d[k]))}
    prev=np.array([lookup.get((i,j-1),-1) for i,j in zip(w.a['meta']['point_id'][k],w.d[k])])
    out=[]
    for tr in ['ct3','klt']:
        y=w.rays(w.xy[tr][k])
        val=(normal*y).sum(1)/np.maximum(length,1.e-10)
        y[:,:2]-=val[:,None]*normal[:,:2]/f**2/np.maximum(length[:,None],1.e-10)
        jac=np.column_stack([np.cross(x,np.cross(y,v)),np.cross(x,y)])/np.maximum(length[:,None],1.e-10)
        pairs=[];z=np.full((len(k),4),np.nan)
        for edge in np.unique(groups):
            q=np.flatnonzero((groups==edge)&valid)
            if len(q)<20:continue
            J=jac[q];e=val[q]
            a=np.ones(len(q))
            for _ in range(5):
                d=np.linalg.lstsq(a[:,None]*J,a*e,rcond=1.e-7)[0]
                res=e-J@d
                a=1/np.hypot(1,res)
            r=rankdata(np.c_[e,abs(e),res,abs(res)],axis=0)
            z[q]=(r-r.mean(0))/r.std(0)
            near=cKDTree(w.a['src'][k[q]]).query_pairs(60,output_type='ndarray')
            if len(near):pairs.append(q[near])
        l,r=np.vstack(pairs).T
        for mode,zz in zip(['signed','abs','residual','abs_residual'],z.T):
            good=(prev>=0)&np.isfinite(zz)&np.isfinite(zz[prev])
            out.append(dict(route=n,tracker=tr,kind=mode,neighbours=len(l),spatial=np.corrcoef(zz[l],zz[r])[0,1],consecutive=good.sum(),temporal=np.corrcoef(zz[prev[good]],zz[good])[0,1]))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:save('partial',sum(pool.map(task,routes),[]))
