"""Disentangle the timing of the scale weights from their total information."""
from restart_cond import *
def controls(n):
    A=load(n);D=dict(np.load(cache/f'{n}.npz'));fit=dict(np.load(OLD/f'signals/{n}-fit.npz'))
    res=[]
    for frac in [0,.25,.5,.75]:
        j=int(len(D['t'])*frac);k=2*j
        a=A.copy()
        for key in ('native','head','pre','post','gyro','at','live'):a[key]=A[key][k:]
        for key in ('log','cov'):a[key]=A[key][j:]
        start=a['pre'][0,0]
        warm=int(np.searchsorted(a['at'],start)) if j else 0
        a['at']=a['at'].copy();a['at'][:warm]=-np.inf
        view={**a,'live':a['live'][warm:]}
        d=optical(D['edges'][j+1:],{k:x[j:] for k,x in fit.items()})
        d['z']=motion(D['t'][j:],D['v'][j:],D['f'][j:]);d['poses']=D['poses'][k:];d['t']=D['t'][j:]
        dyn=change(n,j,'innovation','motion',local=True); w=d['z'][:,1]
        weighted=np.average(dyn,weights=w)
        opts={'double':2.,'matched_offline':weighted}
        if not j:opts.update(reverse_offline=dyn[::-1],half=.5,gate_delayed=np.r_[1.,dyn[:-1]])
        for name,f in opts.items():
            z=d['z'].copy();z[:,1]*=f;z[:,3]=np.exp(-np.minimum(z[:,2],.3*z[:,1])/45.)
            b=estimate(z,d['h'],'base')
            p=apply(a,d,np.ones((len(z),3)),b,d['s'])[warm:]
            r=e.score(view,p); m,u=independent(view,p)
            assert m==r['paired'] and abs(u-r['ape'])<1e-6
            res.append(dict(route=n,model=name,fraction=frac,weighted=weighted,**r))
        print(n,frac,round(weighted,2),[round(float(o['ape']),6) for o in res[-len(opts):]],flush=True)
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=sum(list(pool.map(controls,routes)),[])
    savecsv('controls.csv',outrows)
