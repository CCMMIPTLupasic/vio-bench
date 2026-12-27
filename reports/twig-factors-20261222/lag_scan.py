"""Profile a constant IMU clock error using relative poses on SO(3)."""
from signals import *
from rig.motion_bias import integrate
import json
def full(s,w,linear):
    rate=.5*(w[:-1]+w[1:]) if linear else w[:-1]
    inc=R.from_rotvec(rate*np.diff(s)[:,None]).as_matrix()
    # Associative prefix products.
    k=1
    while k<len(inc):
        inc[k:]=np.einsum('ijk,ikl->ijl',inc[:-k],inc[k:])
        k*=2
    return R.from_matrix(np.concatenate([np.eye(3)[None],inc]))
def at(t,s,w,angles,linear):
    i=(s.searchsorted(t,side='right')-1).clip(0,len(s)-2)
    span=(t-s[i])[:,None]
    rate=w[i]
    if linear:rate=rate+.5*span*(w[i+1]-rate)/(s[i+1]-s[i])[:,None]
    return angles[i]*R.from_rotvec(rate*span)
def scan(n):
    z=dict(np.load('signals/'+n+'.npz'));a=data(n);s=a.get('gstamps',a['stamps'])[:len(a['rates'])];t=a['t'];w=a['rates']
    targets={'klt':z['vis'],'pnp':np.load(f'optical/{n}.npz')['pnp'][:,:3]}
    if n in MOTION:
        gt=a['gt']
        q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
        target=(q[:-1].inv()*q[1:]).as_rotvec();target[(t[:-1]<gt[0,0])|(t[1:]>gt[-1,0])]=np.nan
        targets['ref']=target
    masks={key:(t[:-1]>=s[0]+.02)&(t[1:]<=s[-1]-.02)&np.isfinite(x).all(1)&z['ok']for key,x in targets.items()}
    models={key:R.from_rotvec(np.nan_to_num(x))for key,x in targets.items()}
    grid=np.arange(-15.,16.01,.5)
    results=[];costs={}
    for linear in (False,True):
        angle0=full(s,w,linear)
        for lag in grid:
            q=at(t+lag*.001,s,w,angle0,linear)
            g=q[:-1].inv()*q[1:]
            if lag==0 and not linear:
                ok=masks['pnp']
                np.testing.assert_allclose(g.as_rotvec()[ok],z['raw'][ok],atol=2.e-7)
            for key,v in models.items():
                m=masks[key]
                if not m.any():continue
                err=np.rad2deg((g*v.inv()).as_rotvec()[m])/z['dt'][m,None]
                center=np.median(err,axis=0)
                residual=err-center
                cost=np.linalg.norm(residual,axis=1)
                costs.setdefault(f'{key}_{int(linear)}',[]).append(cost)
                yaw=dot(residual,z['up'][m])
                results.append(dict(route=n,source=key,linear=int(linear),ms=lag,count=len(cost),median=np.median(cost),medyaw=np.median(abs(yaw)),p90=np.percentile(cost,90),rmse=np.mean(cost*cost)**.5))
    # Resample time blocks, preserving the visual coverage mask.
    boots=[];seed=np.random.default_rng(20261222)
    for name,val in costs.items():
        key=name.split('_')[0];m=masks[key];cost=np.array(val)
        scale=np.median(cost[grid==0]);score=np.log1p((cost/scale)**2)
        block=((t[:-1][m]-t[0])/5.).astype(int)
        groups=np.unique(block);summed=np.array([score[:,block==i].sum(1)for i in groups])
        indices=seed.integers(0,len(groups),size=(1000,len(groups)))
        optimum=grid[summed[indices].sum(1).argmin(1)]
        delay=grid[score.mean(1).argmin()]
        a0=score[grid==0].mean();a1=score[grid==5.5].mean()
        boots.append(dict(route=n,source=key,linear=int(name[-1]),n=m.sum(),blocks=len(groups),ms=delay,lo=np.percentile(optimum,2.5),hi=np.percentile(optimum,97.5),rel_55ms=100*(a1/a0-1),cost0=a0,min_cost=score.mean(1).min()))
    print(n,[(r['source'],float(r['ms']),float(r['lo']),float(r['hi']))for r in boots if not r['linear']],flush=True)
    return results,boots
if __name__=='__main__':
    out=list(map(scan,list(CAL)+ALL+SPOT))
    save('lag_profile.csv',sum([r[0]for r in out],[]));save('lag.csv',sum([r[1]for r in out],[]))
