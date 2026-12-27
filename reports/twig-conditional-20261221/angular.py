"""Speed conditioned diagnostic and independent changes of the scale check."""
from reweight import *
from fit_conditional import training,transform,fit,predict,save as savecsv
def spread(x):
    return float(np.median(abs(x-np.median(x))))
def diagnostic(ds):
    obs=[]
    for n,d in ds.items():
        ix=d['innovation_idx'];v,r=d['raw'][ix,:2].T;y=d['innovation'].ravel()
        p=dict(np.load(cache/f'{n}.npz'))
        w=p['z'][ix,1]
        z=p['z'][ix,0]
        for tag,k in [('all',np.ones(len(ix),bool)),('moving',v>.5)]:
            q1,q3=np.quantile(r[k],[.25,.75]);a=k&(r<=q1);b=k&(r>=q3)
            obs.append(dict(route=n,subset=tag,lo_deg=np.degrees(q1),hi_deg=np.degrees(q3),nlo=sum(a),nhi=sum(b),
                low=spread(y[a]),high=spread(y[b]),ratio=spread(y[b])/spread(y[a]),
                raw_ratio=spread(z[b])/spread(z[a]),weight_low=np.median(w[a]),weight_high=np.median(w[b])))
        # Within bins of speed on a moving platform, compare the top and bottom thirds of gyro activity.
        ratios=[];pairs=0
        for indices in np.array_split(np.flatnonzero(v>.5)[np.argsort(v[v>.5])],5):
            if len(indices)<18:continue
            groups=np.array_split(indices[np.argsort(r[indices])],3)
            ratios.append(spread(y[groups[2]])/spread(y[groups[0]]));pairs+=len(groups[0])
        print(n,len(ratios),np.round(ratios,2),flush=True)
        obs.append(dict(route=n,subset='speed_matched',nlo=pairs,nhi=pairs,ratio=np.median(ratios)))
    savecsv('angular.csv',obs)
def gate(n):
    ds={r:dataset(r) for r in routes};data=ds[n]
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);s=d['s']
    X,y,w=training(ds,[r for r in routes if r!=n],'innovation')
    theta=fit(X[:,[1]],y,w,'T');ls=predict(theta,transform(data)[:,[1]])
    flat=predict(fit(X[:,[]],y,w,'T'),transform(data)[:,[]])
    g=np.exp(np.clip(-2*(ls-flat),-np.log(4),np.log(4)))
    gates={'rate':g,'motion':np.exp(np.clip(-2*relative(n,'innovation','motion'),-np.log(4),np.log(4))),
          'motion_local':np.exp(np.clip(-2*relative(n,'innovation','motion',local=True),-np.log(4),np.log(4))),
          'all':np.exp(np.clip(-2*relative(n,'innovation'),-np.log(4),np.log(4)))}
    results=[]
    for mode,u in gates.items():
        z=d['z'].copy();z[:,1]*=u
        z[:,3]=np.exp(-np.minimum(z[:,2],.3*z[:,1])/45.)
        b=estimate(z,d['h'],'base')
        weights=np.ones((len(u),3))
        p=apply(a,d,weights,b,s)
        r=e.score(a,p); m,v=independent(a,p)
        assert r['paired']==m and abs(r['ape']-v)<1.e-6
        results.append(dict(route=n,model='gate_'+mode,**r))
        np.savez_compressed(out/f'{n}-gate_{mode}.npz',p=p,w=u,b=b)
    print(n,[round(k['ape'],4) for k in results],flush=True)
    return results
if __name__=='__main__':
    diagnostic({n:dataset(n) for n in routes})
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=sum(list(pool.map(gate,routes)),[])
    savecsv('gate.csv',outrows)
