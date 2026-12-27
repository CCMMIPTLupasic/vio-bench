"""Split-track and high-frequency IMU experiment. No GT required by the estimator."""
from replay import *
from reference import pairs,align,rms
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from adaptive import pair as linearize
def signal(edges,z,side=None,span=6.):
    # Log deviations with respect to the preceding window, same parameters for every route.
    x=np.log(np.maximum(z[:,:,:4],1.e-10))
    if side is None:x=x.mean(1)
    else:x=x[:,side]
    t=edges[1:]
    rel=np.full_like(x,np.nan)
    for i,ti in enumerate(t):
        past=x[t.searchsorted(ti-span):i]
        if len(past)<4:continue
        ok=np.isfinite(past).sum(0)>=4
        if ok.any():rel[i,ok]=x[i,ok]-np.nanmedian(past[:,ok],axis=0)
    return rel
def get_weights(edges,z,side=None,exponent=1.,span=6.):
    a=signal(edges,z,side,span)
    w=np.exp(np.clip(-exponent*np.nan_to_num(a),-np.log(4),np.log(4)))
    # An inertial edge connects the midpoints of adjacent packets.
    w[1:,2:]=2/(1/w[1:,2:]+1/w[:-1,2:])
    return w
def models(edges,z):
    w=get_weights(edges,z)
    def only(*ks):
        u=np.ones_like(w);u[:,ks]=w[:,ks];return u
    return {'strict':np.ones_like(w),'split':w,'vision':only(0,1),'imu':only(2,3),
            'turn':only(0,2),'length':only(1,3),'vis_t':only(1),'imu_a':only(3),
            'first':get_weights(edges,z,0),'second':get_weights(edges,z,1),
            'weak':get_weights(edges,z,exponent=.5),'full':get_weights(edges,z,exponent=2.),
            'link':w,'delayed':np.vstack((np.ones((1,4)),w[:-1]))}
def solve(a,edges,w,link=False):
    mids=edges[:-1]+.5*np.diff(edges)
    idx={v:i for i,v in enumerate(mids)}
    native_node=vw._node
    def node(t,q,gyro,velocity,force_mean,covariance,gain):
        u=native_node(t,q,gyro,velocity,force_mean,covariance,gain)
        wr,wt=w[idx[t],:2]
        P=np.linalg.inv(vw._prior(covariance,gain))
        d=np.sqrt([wr,wr,wr,1. if link else wt])
        Q=P*np.outer(d,d)
        if link:
            u.normal[:4,:4]-=P
            u.normal*=wt
            u.normal[:4,:4]+=Q
        else:u.normal[:4,:4]+=Q-P
        u.scale_column=Q[:,3]
        return u
    def edge(l,r):
        m=linearize(l,r)
        m.freeze(-np.log(w[idx[r.time],2:]))
        return m.fixed
    with patch.object(vw,'_node',node),patch.object(vw,'_pair',edge):
        return replay(a)
def stats(n,edges,z):
    out=[]
    for k,key in enumerate(['KLT_R','KLT_T','gyro','acc']):
        u,v=[signal(edges,z,i)[:,k] for i in [0,1]]
        valid=np.isfinite(u+v);u,v=u[valid],v[valid]
        low,high=np.quantile(u,[.25,.75])
        out.append(dict(route=n,channel=key,packets=len(z),both=int(np.isfinite(z[:,:,k]).all(1).sum()),count=len(u),
            rho=spearmanr(u,v).statistic,ratio=np.exp(np.median(v[u>=high])-np.median(v[u<=low])),
            mae_base=np.mean(abs(v)),mae_half=np.mean(abs(v-.5*u))))
    return out
def one(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    f=np.load('features/'+n+'.npz');edges,z=f['edges'],f['z']
    baseline=score(ref,ref['live'])
    rows=[]
    for name,w in models(edges,z).items():
        start=time.perf_counter()
        q=solve(a,edges,w,link=name=='link')
        p=publish(a,q)
        elapsed=time.perf_counter()-start
        if name=='strict':validate(p,ref['live'])
        s=score(ref,p);cnt,v=independent(ref,p)
        assert s['paired']==cnt==baseline['paired'] and abs(s['ape']-v)<1.e-6
        np.savez_compressed('paths/'+n+'-'+name+'.npz',p=p,w=w)
        pct=100*(v/baseline['ape']-1)
        rows.append(dict(route=n,model=name,**s,pct=pct,ms=elapsed*1000/len(q)))
        print(n,name,round(v,5),round(pct,3),flush=True)
    return rows,stats(n,edges,z)
if __name__=='__main__':
    Path('paths').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(one,ROUTES))
    save('results.csv',sum(a,[]));save('repeatability.csv',sum(b,[]))
