"""Camera travel on fresh sequences. No TWIG global pose is estimated here."""
from combined import *
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp
from experiment_offset import filter_trace,Settings
def pnp(v,K):
    if len(v)<30:return None
    rays=(v[:,2:4]-K[:2,2])/np.diag(K)[:2]
    xyz=np.column_stack((rays,np.ones(len(v))))/v[:,6:7]
    uv=v[:,4:6].copy()
    try:
        ok,rv,tvec,idx=cv2.solvePnPRansac(xyz,uv,K,None,iterationsCount=80,reprojectionError=1.5,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
        if not ok or idx is None or len(idx)<max(20,len(v)*.4):return
        idx=idx.ravel()
        rv,tvec=cv2.solvePnPRefineLM(xyz[idx],uv[idx],K,None,rv,tvec)
    except cv2.error:return
    g=np.linalg.norm(tvec)
    return g if np.isfinite(g) and g<6 else None
def increments(D,obs):
    cv2.setRNGSeed(20261220)
    j=[]
    for rows in obs:
        pair=[]
        for a,b in ((0,1),(1,2)):
            s=[pnp(rows[(rows[:,0]==i)&(rows[:,1]==k)],D['K']) for i,k in ((a,b),(b,a))]
            s=[x for x in s if x is not None]
            pair.append(np.mean(s) if s else np.nan)
        j.append(pair)
    return np.array(j)
def gt_steps(D,g):
    t=D['t']; q=np.clip(t,g[0,0],g[-1,0])
    x=interp1d(g[:,0],g[:,1:4],axis=0)(q)
    r=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(q)
    y=x+r.apply(D['T'][:3,3])
    y[q!=t]=np.nan
    return np.linalg.norm(np.diff(y,axis=0),axis=1).reshape(-1,2)
def methods(n):
    f=dict(np.load(folder/(n+'-fit.npz')))
    old=dict(np.load(folder/(n+'-pairs.npz')))
    t=f['t'];raw=old['fixed'][:,:,0]
    strong=filter_trace(np.c_[t,raw],Settings(mode='soft',response=.2))[:,2]
    return dict(base=t*0,old=strong,dual=dual(t,f,Guard())[:,2],paired=dual(t,f,Guard(paired=True))[:,2])
def intervals(n,D,p,y,est):
    t=D['t'][2::2];m=np.isfinite(p)&np.isfinite(y)
    for k in range(0,len(t),42):
        sl=slice(k,k+42);ok=m[sl]
        if len(ok)!=42:continue
        ref=y[sl][ok].sum()
        good=ok.mean()>=.8 and ref>=5
        row=dict(route=n,start=t[k]-D['t'][0]-.24,end=t[k+41]-D['t'][0],total=ok.size,valid_steps=ok.sum(),gt_m=ref,accepted=int(good))
        for key,z in est.items():row[key]=(p[sl]*(1.+z[sl,None]))[ok].sum()
        yield row
def compute(n):
    p=Path('frames')/n
    D,obs=read(n)
    d=increments(D,obs)
    est=methods(n)
    g=np.load(p/'reference.npz')['gt'] if n in ('long','penno') else load(n)['gt']
    ref=gt_steps(D,g)
    stats=list(intervals(n,D,d,ref,est))
    save('local-'+n+'.csv',stats)
    np.savez_compressed('paths/local-'+n+'.npz',gt=ref,length=d,**est)
    rows=[]
    for k in est:
        a=np.array([[r[k],r['gt_m']] for r in stats if r['accepted']])
        if not len(a):continue
        err=a[:,0]-a[:,1]
        rows.append(dict(route=n,tag=k,total=len(stats),valid=len(a),frame_percent=100*np.isfinite(d).mean(),MAE=np.mean(abs(err)),RMSE=np.mean(err**2)**.5,weighted_pct=100*abs(err).sum()/a[:,1].sum(),signed_pct=100*err.sum()/a[:,1].sum(),path_m=a[:,1].sum()))
        print(n,k,len(a),len(stats),[round(rows[-1][u],3) for u in ('MAE','weighted_pct','signed_pct')],flush=True)
    return rows
if __name__=='__main__':
    save('local-summary.csv',sum(map(compute,sys.argv[1:] or ['m3ed','sand','ponds','city','long','penno']),[]))
