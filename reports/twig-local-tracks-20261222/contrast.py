from measure import *
def remote(a,seed=421):
    # Draw without replacement at the same s,t. Use as many depth-bearing controls as nearby supports.
    rng=np.random.default_rng(seed)
    P=a['points'];o=a['obs'];nn=a['nn'];ix=a['ix']
    pt=P[o[:,0].astype(int)]
    key=pt[:,0]*100+o[:,1]
    near=((nn>=0)&(pt[nn,3]>0)).sum(1)
    order=np.argsort(key,kind='stable')
    far=np.full_like(nn,-1)
    rank=np.full(len(o),-1);rank[ix]=np.arange(len(ix))
    for group in np.split(order,np.where(np.diff(key[order]))[0]+1):
        pool=group[pt[group,3]>0]
        if len(pool)<6:continue
        row=rank[pool];row=row[row>=0];row=row[near[row]>=5]
        if not len(row):continue
        dist=norm(pt[ix[row],None,1:3]-pt[None,pool,1:3])
        good=dist>60
        usable=good.sum(1)>=near[row]
        slots=np.argsort(np.where(good,rng.random(good.shape),np.inf),axis=1)[:,:nn.shape[1]]
        far[row,:slots.shape[1]]=np.where(usable[:,None]&(np.arange(slots.shape[1])<near[row,None]),pool[slots],-1)
    gyro=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    return model('depth',a,ix,far,gyro)

def lidar(n,a,mode):
    d=np.load('inputs/'+n+'_lidar.npz');D=d['patch'].astype(float)
    ok=((D>0).sum(1)>=5)&(D.max(1)<1.1*np.where(D>0,D,np.inf).min(1))
    rho=np.zeros(len(a['points']))
    rho[d['ids'][ok]]=np.nanmedian(np.where(D[ok]>0,D[ok],np.nan),axis=1)
    r=rho[a['id']]
    g=a['gt'];t=a['time'];T=a['T'];K=a['K'];s=a['s'];j=a['t']
    body=bridge(a,t) if mode=='bridge' else Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    X=(cam[j].inv()*cam[s]).apply(ray)+cam[j].inv().apply(p[s]-p[j])*r[:,None]
    proj=X[:,:2]/np.maximum(.1,X[:,2:])*np.diag(K)[:2]+K[:2,2]
    valid=(r>.025)&(r<1)&(X[:,2]>.1)&(proj>=0).all(1)&(proj<[640,400]).all(1)
    return np.where(valid[:,None],proj,np.nan)

def compare(n):
    a=load(n);f=remote(a);rows=[]
    loc=a['depth'][:,:2];raw=a['target']
    for mode in ('slerp','bridge'):
        epi=reference(a,mode)
        ref=lidar(n,a,mode)
        for test in ('epi','lidar'):
            calc=epi if test=='epi' else lambda v:norm(v-ref)
            u=calc(raw);v=calc(loc);z=calc(f[:,:2])
            for sub,sel in [('near',np.isfinite(v)),('matched',np.isfinite(v+z)),('late',np.isfinite(v)&(a['age']>=10))]:
                q=sel&np.isfinite(u)
                if not q.any():continue
                rows.append(dict(route=n,mode=mode,test=test,sample=sub,N=q.sum(),klt=u[q].mean(),near=v[q].mean(),
                    far=z[q].mean() if sub=='matched' else np.nan,wins=(v[q]<u[q]).mean(),med_klt=np.median(u[q]),med_near=np.median(v[q]),
                    med_far=np.median(z[q]) if sub=='matched' else np.nan,q95_klt=np.percentile(u[q],95),q95_near=np.percentile(v[q],95)))
    return rows
if __name__=='__main__':save('contrast',sum([compare(n)for n in names],[]))
