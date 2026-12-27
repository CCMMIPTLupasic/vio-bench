"""One point per cell and frame pair. Estimate translation from other cells using gyro rotation and depth."""
from horizon import *
from scipy.stats import rankdata
from scipy.spatial import cKDTree
def choose(groups,score):
    order=np.lexsort((score,groups))
    return order[np.r_[True,np.diff(groups[order])>0]]
def groups_for(w,k):
    src=w.a['src'][k];edge=w.ix[k]
    cell=np.floor(src/80.).astype(int)
    key=cell[:,0]+16*cell[:,1]
    # retain all observations if grid alone would break minimum edge size
    gi=np.unique(np.c_[edge,key],axis=0,return_index=True)[1]
    few=np.bincount(edge[gi],minlength=len(w.i))[edge]<3
    key[few]=np.arange(len(edge))[few]+1000
    code=np.unique(np.c_[edge,key],axis=0,return_inverse=True)[1].ravel()
    return code
def gyro_score(w,k,g,tr):
    edge=w.ix[k]
    xy=w.xy[tr][k]
    x=w.x[k];f=w.f
    y=w.rays(xy)
    H=np.tile(np.eye(3)[:2],(len(k),1,1))
    H[:,:,2]=-y[:,:2]
    H*=f[None,:,None]*w.a['rho'][k,None,None]
    r=(y[:,:2]*x[:,2:]-x[:,:2])*f
    M=np.einsum('nji,njk->nik',H,H)
    b=np.einsum('nji,nj->ni',H,r)
    def sums(idx,z):
        return np.stack([np.bincount(idx,weights=a) for a in z.T],axis=1)[idx]
    def other(z):return sums(edge,z)-sums(g,z)
    # Exact leave-cell-out linear least squares with mild numerical damping.
    A=other(M.reshape(-1,9)).reshape(-1,3,3)
    v=np.linalg.solve(A+np.eye(3)*1.e-7,other(b)[:,:,None])[:,:,0]
    h=v[:,:2]*x[:,2:]-v[:,2:]*x[:,:2]
    u=h/np.maximum(norm(h)[:,None],1.e-10)
    score=np.abs((u[:,::-1]*[1,-1]*r).sum(1))/np.maximum(.1,x[:,2])
    score[(norm(h)<1.e-7)|(x[:,2]<.1)]=0
    return score
def dependence(w,k,tr):
    # Signed cross-track deviation, evaluated only through reference poses.
    _,_,_,_,_,_,rgb,p,_,_,f=geometry(w.a)
    i,j=w.s[k],w.d[k]
    x=(rgb[j].inv()*rgb[i]).apply(w.rays(w.a['src'][k]))
    v=rgb[j].inv().apply(p[i]-p[j])
    h=(v[:,:2]*x[:,2:]-v[:,2:]*x[:,:2])*f
    u=h/np.maximum(norm(h)[:,None],1.e-10)
    val=((w.xy[tr][k]-w.a['K'][:2,2]-f*x[:,:2]/np.maximum(.1,x[:,2:]))*u[:,::-1]*[1,-1]).sum(1)
    valid=(norm(v)>.02)&(norm(h)>1.e-7)&(x[:,2]>.1)
    groups=w.ix[k]
    pairs=[];z=np.full(len(k),np.nan)
    for edge in np.unique(groups):
        q=np.flatnonzero((groups==edge)&valid)
        if len(q)<10:continue
        r=rankdata(val[q])
        if r.std()==0:continue
        z[q]=(r-r.mean())/r.std()
        near=cKDTree(w.a['src'][k[q]]).query_pairs(60,output_type='ndarray')
        if len(near):pairs.append(q[near])
    left,right=np.vstack(pairs).T
    lookup={(i,j):p for p,(i,j) in enumerate(zip(w.a['meta']['point_id'][k],w.d[k]))}
    prev=np.array([lookup.get((i,j-1),-1) for i,j in zip(w.a['meta']['point_id'][k],w.d[k])])
    good=(prev>=0)&np.isfinite(z)&np.isfinite(z[prev])
    return dict(neighbours=len(left),spatial=np.corrcoef(z[left],z[right])[0,1],consecutive=good.sum(),temporal=np.corrcoef(z[prev[good]],z[good])[0,1])
def task(n):
    w=Window(n);out=[];corr=[]
    for matched in [True,False]:
        w.support(matched)
        for tr in (['ct3','klt'] if matched else ['ct3']):
            k=np.flatnonzero(w.valid);g=groups_for(w,k)
            corr.append(dict(route=n,tracker=tr,pool=w.pool,**dependence(w,k,tr)))
            score=gyro_score(w,k,g,tr)
            count=np.bincount(g)
            for mode in ['one_gyro','soft','flat']+(['one_ct3'] if tr=='ct3' else [])+['random']*5:
                seed=len([r for r in out if r['tracker']==tr and r['pool']==w.pool and r['mode']=='random']) if mode=='random' else 0
                rng=np.random.default_rng(seed)
                mask=w.valid.copy();weights=np.ones(len(mask))
                if mode in ['soft','flat']:
                    b=1/(1+score**2) if mode=='soft' else np.ones(len(g))
                    weights[k]=b/np.bincount(g,weights=b)[g]
                else:
                    v=score if mode=='one_gyro' else (w.a['meta']['uncertainty_px'][k] if mode=='one_ct3' else rng.random(len(k)))
                    used=choose(g,v)
                    mask[:]=False;mask[k[used]]=True
                    assert mask.sum()==len(count)
                out.append(w.fit(tr,mode,mask,seed,weights))
            print(n,tr,w.pool,flush=True)
    save('sel-'+n,out)
    return out,corr
if __name__=='__main__':
    with ProcessPoolExecutor(3)as pool:res=list(pool.map(task,routes))
    save('selection',sum([r[0]for r in res],[]))
    save('dependence',sum([r[1]for r in res],[]))
