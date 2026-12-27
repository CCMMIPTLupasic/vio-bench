"""GT-only interventions. Compare signed yaw on the intersection of valid observations."""
from diagnose import *
from correlations import truth
def measure(n):
    D,K,T,C,t,obs=setup(n)
    G,pos,up,valid=reference(n,t)
    cam=G*C;pos=pos+G.apply(T[:3,3])
    o,gt=truth(n)
    data=[]
    for k in np.flatnonzero(np.isfinite(o['klt']+gt)):
        U,pts=pairs(k,D,T,t,obs)
        raw=C*R.from_matrix(U).inv()*C.inv()
        rot=G[k].inv()*G[k+1]
        def yaw(x):return np.rad2deg((x*rot.inv()).as_rotvec()@o['axis'][k])/o['dt'][k]
        alt=[];metrics=[]
        for i,j,v in [(k,k+1,pts[0]),(k+1,k,pts[1])]:
            a,top,u=parts(v,K,cam[j].inv()*cam[i],cam[j].inv().apply(pos[i]-pos[j]))
            alt.append(u);metrics.append(a)
        v=np.vstack(metrics)
        row=dict(route=n,idx=k,time=t[k],dt=o['dt'][k],raw=yaw(raw),n=len(v),flow=np.median(v[:,0]),depth=np.median(v[:,1]),cross=np.median(v[:,3]),along=np.median(v[:,4]))
        row['original']=yaw(oriented(U,pts,K,C,FB[n]))
        for tag in ('fix_along','fix_cross','exact'):
            r=oriented(U,[a[tag] for a in alt],K,C,FB[n])
            row[tag]=np.nan if r is None else yaw(r)
        data.append(row)
    print(n,len(data),flush=True)
    save('result/'+n+'-loc.csv',data)
    return data
def stats(data):
    out=[]
    for n,start in [('m3ed',0),('ponds',0),('sand',0),('city',0),('city',310.8),('sand',66),('sand',116.4),('ponds',112.8)]:
        keys=['original','fix_along','fix_cross','exact','raw']
        v=[r for r in data if r['route']==n and (not start or start-.001<=float(r['time'])<start+1.199)]
        arr=np.array([[float(r[k])for k in keys]for r in v])
        ok=np.isfinite(arr).all(axis=1)
        for k,y in zip(keys,arr[ok].T):
            out.append(dict(route=n,start=start,model=k,n=int(ok.sum()),available=len(v),mean=y.mean(),rmse=np.mean(y*y)**.5,angular_sum=y.sum()*.12))
    save('local_summary.csv',out)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:rows=sum(pool.map(measure,ROUTES[:4]),[])
    save('interventions.csv',rows)
    stats(rows)
