from filters import *
def selected(d):
    z,h=d['z'],d['h'];base=estimate(z,h,'base')
    a,b,c=kalman(z,h,k=0),kalman(z,h),kalman(z,h,True)
    cur=depth(d)
    return dict(base=(base,d['s']),kf_constant=(a,d['s']),depth_constant=(a,cur),
                depth_scale_kf=(b,cur),depth_beta_kf=(c,cur))
def restart(n):
    A=load(n);D=dict(np.load(cache/f'{n}.npz'));fit=dict(np.load(OLD/f'signals/{n}-fit.npz'))
    out=[]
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
        d['z']=motion(D['t'][j:],D['v'][j:],D['f'][j:]);d['poses']=D['poses'][k:]
        for name,(b,s) in selected(d).items():
            p=replay_cached(a,d,b,s)[warm:]
            r=e.score(view,p); m,u=independent(view,p)
            assert m==r['paired'] and abs(u-r['ape'])<1e-6
            if not j and name!='depth_constant':e.validate(p,np.load(cache/f'{n}-{name}.npz')['p'])
            out.append(dict(route=n,model=name,fraction=frac,start=start,**r))
        print(n,frac,[round(o['ape'],4) for o in out[-5:]],flush=True)
    save(str(dst/f'restart-{n}.csv'),out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(restart,cams)),[])
    save('restart.csv',out)
