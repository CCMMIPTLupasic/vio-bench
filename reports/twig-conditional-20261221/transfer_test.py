from restart_cond import *
from fit_conditional import family,training,transform,predict,fit
from innovation import adapt
from filters import depth,kalman
def test(n):
    ds={r:dataset(r) for r in routes};data=ds[n]
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);s=depth(d)
    z=d['z'].copy();h=d['h'];unit=np.ones((len(h),3))
    model=plans(n,0,d)
    mult=change(n,0,'innovation','motion',local=True);zz=z.copy();zz[:,1]*=mult
    train=[r for r in routes if family[r]!=family[n]]
    X,y,w=training(ds,train,'innovation')
    ls=predict(fit(X[:,:3],y,w,'T'),transform(data)[:,:3])
    t=data['t'];base=np.array([np.median(ls[t.searchsorted(ti-6.):i]) if i else ls[0] for i,ti in enumerate(t)])
    gf=np.exp(np.clip(-2*(ls-base),-np.log(4),np.log(4)))
    familyw=np.c_[change(n,0,'rotation',hold='family'),change(n,0,'velocity',hold='family',local=True),np.ones(len(t))]
    w0=model['combo_rv'][0]
    def gate(mul):
        v=z.copy();v[:,1]*=mul;v[:,3]=np.exp(-np.minimum(v[:,2],.3*v[:,1])/45.)
        return estimate(v,h,'base')
    variants={'beta':(unit,kalman(z,h,True),s),
       'beta_combo':(w0,kalman(zz,h,True),s),
       'beta_pair':(w0,kalman(z,h,True),s),
       'adaptive':(unit,adapt(z,h,'opposite')[:,0],s),
       'adaptive_combo':(w0,adapt(zz,h,'opposite')[:,0],s),
       'combo_family':(familyw,gate(gf),d['s']),
       'combo_lag':(np.vstack([unit[:1],w0[:-1]]),gate(np.r_[1.,mult[:-1]]),d['s'])}
    results=[]
    for name,(u,b,st) in variants.items():
        p=apply(a,d,u,b,st)
        if name=='beta':e.validate(p,np.load(cache/f'{n}-depth_beta_kf.npz')['p'])
        if name=='adaptive':e.validate(p,np.load(P.parent/'twig-innovations-20261221/traces'/f'{n}-opposite.npz')['p'])
        r=e.score(a,p); m,v=independent(a,p)
        assert m==r['paired'] and abs(v-r['ape'])<1e-6
        results.append(dict(route=n,model=name,**r))
        np.savez_compressed(out/f'{n}-{name}.npz',p=p,w=u,b=b)
    print(n,[round(float(k['ape']),6) for k in results],flush=True)
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=sum(list(pool.map(test,routes)),[])
    savecsv('transfer.csv',outrows)
