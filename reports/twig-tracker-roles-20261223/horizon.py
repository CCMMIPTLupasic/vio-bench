"""Common-support tracker and temporal edge ablation on M3ED saved windows."""
from graph import *
from concurrent.futures import ProcessPoolExecutor
routes='m3ed sand ponds long spot_easy spot_hard'.split()
def budget(s,t,base,extra,seed):
    # Keep every short edge connected by at least 3 points. Match total incoming observations per target.
    rng=np.random.default_rng(seed)
    take=base.copy()
    for b in np.unique(t[base]):
        short=np.flatnonzero(base&(t==b))
        long=np.flatnonzero(extra&(t==b))
        if min(len(short)-3,len(long))<3:continue
        assert np.unique(s[short]).size==1
        groups=[rng.permutation(long[s[long]==a]) for a in np.unique(s[long])]
        q=len(short)-3
        add=[]
        for k in rng.permutation(len(groups)):
            if q>=3:
                add.extend(groups[k][:3]);q-=3
        if q:
            pool=np.setdiff1d(long[np.isin(s[long],s[add])],add)
            add.extend(rng.permutation(pool)[:q])
        if add:
            take[rng.permutation(short)[:len(add)]]=False
            take[add]=True
    assert np.array_equal(np.bincount(t[take]),np.bincount(t[base]))
    return take

class Window:
    def __init__(self,n):
        a=dict(np.load('inputs/'+n+'.npz'))
        ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
        self.n=n;self.a=a;self.rays=rays;self.gyro=gyro;self.p=p;self.f=f;self.t=t
        self.s,self.d=i[ix],j[ix]
        self.age=self.d-self.s
        self.xy={'ct3':a['coords'][np.arange(len(ix)),a['count']-1],'klt':a['lk']}
        self.ix=ix
        self.i=i;self.j=j
        self.R=gyro[j].inv()*gyro[i]
        self.x=self.R[ix].apply(rays(a['src']))
        assert np.array_equal(self.age,a['meta']['target']-a['meta']['source'])
        assert len(t)==84
    def support(self,matched):
        a=self.a;v=(a['rho']>0)
        if matched:v&=a['fb']<.5
        use=np.bincount(self.ix[v],minlength=len(self.i))>=3
        short=use&(self.j-self.i<=2)
        A=sparse.csr_matrix((np.ones(short.sum()),(self.i[short],self.j[short])),shape=(len(self.t),len(self.t)))
        _,cc=connected_components(A,directed=False)
        self.subset=cc==np.bincount(cc).argmax()
        self.valid=v&use[self.ix]&self.subset[self.s]&self.subset[self.d]
        self.pool='common' if matched else 'ct3_visible'
    def fit(self,tracker,key,mask,seed=-1,weights=None):
        a=self.a;xy=self.xy[tracker];idx=self.ix[mask]
        ids,rev,cnt=np.unique(idx,return_inverse=True,return_counts=True)
        assert cnt.min()>=3
        verts=np.cumsum(self.subset)-1
        i,j=verts[self.i[ids]],verts[self.j[ids]]
        t=self.t[self.subset];p=self.p[self.subset];g=self.gyro[self.subset]
        assert np.isfinite(xy[mask]).all()
        w=np.ones(mask.sum()) if weights is None else weights[mask]
        q,it,step=solve(i,j,len(t),rev.ravel(),self.x[mask],self.rays(xy[mask]),g,a['rho'][mask],self.f,w)
        delta=align(q,p)-p
        centered=p-p.mean(0);pos=delta+centered
        k=np.sum(centered*pos)/np.sum(pos**2)
        u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
        return dict(route=self.n,pool=self.pool,tracker=tracker,mode=key,seed=seed,poses=len(t),N=len(idx),edges=len(ids),long_share=(self.age[mask]>2).mean(),ape=rms(delta),sim3=rms(k*pos-centered),scale=k,rpe=rms(delta[u]-delta[v]),it=it,step=step)
def task(n):
    w=Window(n);out=[]
    for matched in [True,False]:
        w.support(matched)
        short=w.valid&(w.age<=2);extra=w.valid&(w.age>2)
        variants=[('max2',short,-1),('max4',w.valid&(w.age<=4),-1),('max9',w.valid,-1)]
        for seed in range(10):
            variants.append(('equal9',budget(w.s,w.d,short,extra,seed),seed))
        for tr in (['ct3','klt'] if matched else ['ct3']):
            for key,mask,seed in variants:
                out.append(w.fit(tr,key,mask,seed))
            print(n,w.pool,tr,len(out),flush=True)
    save('horizon-'+n,out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:save('horizon',sum(pool.map(task,routes),[]))
