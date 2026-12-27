"""Verify the exploratory combination on shifted starts from the same frozen tracks."""
from reweight import *
from fit_conditional import save as savecsv
def change(n,j,target,tag='all',hold='route',local=False):
    arr=np.load(P/(target+'-pred.npz'))
    pre=f'{hold}_{n}_T_'
    s=arr[pre+tag][j:]
    base=arr[pre+'flat'][j:]
    if local:
        t=dataset(n)['t'][j:]
        base=np.array([np.median(s[t.searchsorted(ti-6.):i]) if i else s[0] for i,ti in enumerate(t)])
    return np.exp(np.clip(-2*(s-base),-np.log(4),np.log(4)))
def plans(n,j,d):
    z=d['z'].copy();h=d['h']
    one=np.ones(len(z));unit=np.c_[one,one,one]
    base=estimate(z,h,'base')
    rot=change(n,j,'rotation');vel=change(n,j,'velocity',local=True)
    fac=change(n,j,'innovation','motion',local=True)
    z[:,1]*=fac;z[:,3]=np.exp(-np.minimum(z[:,2],.3*z[:,1])/45.)
    adjusted=estimate(z,h,'base')
    return {'strict':(unit,base),'rotation':(np.c_[rot,one,one],base),
       'local_v':(np.c_[one,vel,one],base),'gate_motion_local':(unit,adjusted),
       'combo_r':(np.c_[rot,one,one],adjusted),'combo_rv':(np.c_[rot,vel,one],adjusted)}
def part(n):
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
        for name,(w,b) in plans(n,j,d).items():
            p=apply(a,d,w,b,d['s'])[warm:]
            r=e.score(view,p); m,u=independent(view,p)
            assert m==r['paired'] and abs(u-r['ape'])<1e-6
            if not j and not name.startswith('combo'):e.validate(p,np.load(out/f'{n}-{name}.npz')['p'])
            if not j and name.startswith('combo'):np.savez_compressed(out/f'{n}-{name}.npz',p=p,w=w,b=b)
            res.append(dict(route=n,model=name,fraction=frac,start=start,**r))
        print(n,frac,[round(float(o['ape']),6) for o in res[-6:]],flush=True)
    savecsv(out/f'cuts-{n}.csv',res)
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=sum(list(pool.map(part,routes)),[])
    savecsv('starts.csv',outrows)
