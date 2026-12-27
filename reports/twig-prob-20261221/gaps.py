from angles import setup,pairs
from rescue import rescue
from replay_transfer import *
def calculate(n):
    v,ref=dataset(n)
    D,K,T,C,t,obs=setup(n)
    pre=ref['pre'];rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    raw=np.load('result/'+n+'-epi.npz')
    M=['fix','soft','epi','gyro','existing']
    a={m:np.full_like(v['base'],np.nan)for m in M}
    a['gyro']=raw['gyro'];a['epi']=raw['epi']
    N=R.from_quat(ref['native'][:,4:])
    a['existing']=(N[:-1].inv()*N[1:]).as_rotvec()
    gaps=[];miss=~v['ok_base']
    if n in ROUTES[:4]:
        G,_,up,valid=reference(n,t)
        tilt=R.from_quat(np.load('cache/'+n+'.npz')['base_tilt'][:,4:])
    for k in np.flatnonzero(miss):
        U,pts=pairs(k,D,T,t,obs)
        tr=[cam[k+1].inv().apply(p[k]-p[k+1]),cam[k].inv().apply(p[k+1]-p[k])]
        if U is not None:
            for tag in ['fix','soft']:
                r=rescue(pts,U,K,C,FB[n],tr,tag=='soft')
                if r is not None:a[tag][k]=r.as_rotvec()
        row=dict(route=n,idx=k,time=t[k],tracks=min(map(len,pts)),speed=np.linalg.norm(tr[0])/(t[k+1]-t[k]))
        test=n in ROUTES[:4] and valid[k] and valid[k+1]
        def err(q):
            return np.rad2deg((G[k]*q*G[k+1].inv()).as_rotvec()@up)
        row['pre']=err(tilt[k].inv()*tilt[k+1]) if test else np.nan
        for tag in M:
            ok=np.isfinite(a[tag][k]).all()
            row[tag+'_valid']=int(ok)
            row[tag]=err(R.from_rotvec(a[tag][k])) if ok and test else np.nan
        gaps.append(row)
    variants={'fill':v['base'].copy(),'fill_w':v['softpoint'].copy(),'fill_e':v['base'].copy(),'fill_g':v['base'].copy()}
    for tag,m in zip(variants,['fix','soft','epi','gyro']):variants[tag][miss]=a[m][miss]
    np.savez_compressed('gaps/'+n+'-obs.npz',**variants)
    data={}
    for tag,inc in variants.items():
        u,tr=poses(ref,inc,RobustTurn(rate_correction=value()))
        data[tag+'_us']=u;data[tag+'_angle']=tr
    np.savez_compressed('gaps/'+n+'.npz',**data)
    save('gaps/'+n+'.csv',gaps)
    return gaps,run_one(n,source='gaps',dest='paths_gap')
if __name__=='__main__':
    for d in ('gaps','paths_gap'):Path(d).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:
        a,b=zip(*pool.map(calculate,['sand','ponds','m3ed','city','summer','winter','rosario']))
    save('gaps.csv',sum(a,[]));save('gap_scores.csv',sum(b,[]))
