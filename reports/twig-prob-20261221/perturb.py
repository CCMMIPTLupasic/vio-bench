"""Inject matched local horizontal target errors. Precomputed pose and tracks outside the patch are held."""
from angles import *
from track_weight import estimate_pair
from correlations import truth
from replay import save
def task(n):
    D,K,T,C,t,obs=setup(n);o,gt=truth(n)
    pre=np.load('inputs/'+n+'-ref.npz')['pre'];rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    base=np.load('result/'+n+'-angles.npz')['base']
    used=np.load('result/'+n+'-compare.npz')['softpoint']
    rows=[]
    for k in np.flatnonzero(np.isfinite(gt+o['klt'])):
        U,pts=pairs(k,D,T,t,obs)
        rng=np.random.default_rng(20261221+int(k))
        # Sample a tracked location, use the same neighbourhood in the two directions.
        pos=pts[0][rng.integers(len(pts[0])),2:4]
        masks=[]
        for i,v in enumerate(pts):
            q=v[:,2:4] if not i else v[:,4:6]
            ids=np.argsort(np.linalg.norm(q-pos,axis=1))
            masks.append(ids[:round(.2*len(q))])
        def signed_delta(x,y):
            return np.rad2deg((R.from_rotvec(x)*R.from_rotvec(y).inv()).as_rotvec()@o['axis'][k])/o['dt'][k]
        sign=rng.choice([-1,1])
        for shift in (1.,3.):
            a,b=[v.copy()for v in pts]
            a[masks[0],4]+=shift*sign
            b[masks[1],4]-=shift*sign
            z=oriented(U,[a,b],K,C,FB[n])
            q,ok=estimate_pair([a[:,2:7],b[:,2:7]],K,C,U,cam[k+1].inv().apply(p[k]-p[k+1]),cam[k].inv().apply(p[k+1]-p[k]),FB[n])
            rows.append(dict(route=n,idx=k,px=shift,original_ok=int(z is not None),weighted_ok=int(ok),
                             original=signed_delta(z.as_rotvec(),base[k]) if z is not None else np.nan,
                             weighted=signed_delta(q,used[k]) if ok else np.nan))
    print(n,len(rows),flush=True);return rows
def stats(rows):
    out=[]
    for n in ['all']+ROUTES[:4]:
        for px in (1.,3.):
            r=[v for v in rows if (n=='all'or n==v['route'])and v['px']==px]
            u=[v for v in r if v['original_ok'] and v['weighted_ok']]
            result=dict(route=n,px=px,total=len(r),common=len(u))
            for tag in ('original','weighted'):
                x=abs(np.array([v[tag]for v in u]))
                result.update({tag+'_count':sum(v[tag+'_ok']for v in r),tag+'_median':np.median(x),tag+'_p95':np.percentile(x,95),tag+'_rmse':np.mean(x*x)**.5})
            out.append(result)
    save('perturb_summary.csv',out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:rows=sum(pool.map(task,ROUTES[:4]),[])
    save('perturb_steps.csv',rows);stats(rows)
