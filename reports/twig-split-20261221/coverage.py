"""Exploratory follow-up. Change only support for sparse pairs or exclude low-count estimates."""
from robustness import *
from features import visual
def sparse_trial(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    f=np.load('features/'+n+'.npz');edges,z=f['edges'],f['z']
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    rng=np.random.default_rng(9001)
    extra=z.copy()
    for k in np.flatnonzero(~np.isfinite(z[:,:,0]).all(1)):
        x=groups[k]
        two=[]
        for i in [0,1]:
            q=x[(x[:,0]==i)&(x[:,1]==i+1)&(x[:,6]>0.)&np.isfinite(x).all(1)].astype(float)
            if len(q)<20:break
            R,T=[],[]
            for trial in range(2):
                u,v=[visual(q[g],o['K']) for g in np.array_split(rng.permutation(len(q)),2)]
                if u is None or v is None:continue
                R.append((Rotation.from_matrix(u[0]).inv()*Rotation.from_matrix(v[0])).magnitude())
                T.append(np.linalg.norm(u[1]-v[1]))
            if len(R)!=2:break
            two.append(np.stack([R,T],axis=1))
        if len(two)==2:
            # Adjust for a factor of two in sample size per fit.
            extra[k,:,:2]=np.sqrt(np.sum(np.square(two),axis=0))
    w=get_weights(edges,z)
    added=(~np.isfinite(z[:,:,0]).all(1))&np.isfinite(extra[:,:,0]).all(1)
    more=w.copy()
    more[added,:2]=get_weights(edges,extra)[added,:2]
    low=z[:,:,4].min(1)<80
    options={'extended':more}
    for name,keep in [('dense',~low),('sparse',low)]:
        u=w.copy();u[~keep,:2]=1.
        options[name]=u
    out=[]
    for name,u in options.items():
        row=evaluate(a,ref,n,name,edges,u)
        row.update(added=int(added.sum()),dense=int((~low).sum()),used=int(np.any(u[:,:2]!=1.,axis=1).sum()))
        out.append(row)
    print(n,len(z),added.sum(),sum(~low),[round(r['pct'],3) for r in out],flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(sparse_trial,ROUTES),[])
    save('coverage.csv',out)
