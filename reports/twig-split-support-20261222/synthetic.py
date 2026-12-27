"""Known zero calibration offset. Pure lateral translation and a static scene."""
import numpy as np
from tools.native_joint.rank_support import rank_support
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from tools.native_joint import joint_packet as jp
from tools.native_joint.disparity_bias import _fit
from tools.native_joint.test_packet_scale import K,trajectory
from validate_ct import save

def trial(seed,flow_sd,stereo_sd,steps=80,fitfun=_fit,bias=0.):
    rng=np.random.default_rng(seed)
    p=trajectory(3)
    p[:,1]=[0.,.08,.16]
    gyro=Rotation.identity(3)
    model=SimpleNamespace(K=K,T=np.eye(4),noise=jp.PacketNoise(ray_power=1.,preferred_tracks=32,cross_track_px=1.2))
    fb=40.
    states={k:(np.zeros(2),np.eye(2)*.25)for k in ('full','large','random','true','forecast','rank')}
    totals={k:[] for k in states}
    for t in range(steps):
        # d in [4,20] and fb=40. A lateral 0.08m step makes parallax numerically equal to d.
        n=512
        ii,jj=np.repeat(np.array([[0,1],[1,0],[1,2],[2,1]]),n//4,axis=0).T
        src=rng.uniform([40.,40.],[600.,360.],(n,2))
        d=rng.uniform(4.,20.,n)
        dest=src+rng.normal(0.,flow_sd,(n,2))
        dest[:,0]+=(ii-jj)*d
        rho=(d+bias+stereo_sd*rng.standard_normal(n))/fb
        rows=np.column_stack([ii,jj,src,dest,rho])
        _,rat,px,epi=jp.measure(p,rows,K,np.eye(4))
        large,count=jp._support(rat,px,epi,model.noise)
        sets=dict(full=np.arange(n),large=np.flatnonzero(large),random=rng.choice(n,count,replace=False),
                  true=np.argsort(d)[-count:],forecast=np.argsort(rho)[-count:])
        sets['rank']=np.flatnonzero(rank_support(rat,px,epi,model.noise,rows,fb,count))
        for k,indices in sets.items():
            mu,C=states[k]
            z=rows[indices].copy()
            z[:,6]-=(mu[0]+mu[1]*(z[:,2]-K[0,2])/K[0,0])/fb
            _,rat,_,_=jp.measure(p,z,K,np.eye(4))
            gain=jp._weighted_median(rat,jp._ray_weights(z,K,1.))
            try:fit=fitfun(p,gyro,z,model,gain,fb,np.zeros(3),C)
            except np.linalg.LinAlgError:continue
            if fit is None:continue
            delta,cov=fit
            states[k]=mu+delta,cov
            totals[k].append(np.std(d[indices]))
    return [dict(seed=seed,flow_sd=flow_sd,stereo_sd=stereo_sd,support=k,updates=len(totals[k]),spread=np.mean(totals[k]),b=mu[0],s=mu[1],sigma_b=np.sqrt(C[0,0])) for k,(mu,C) in states.items()]

if __name__=='__main__':
    rows=[]
    for f,d in [(0,0),(.7,0),(0,.5),(.7,.5)]:
        results=[r for seed in range(12) for r in trial(seed,f,d)]
        rows+=results
        for key in ('full','large','random','true','forecast','rank'):
            a=[r for r in results if r['support']==key]
            print(f,d,key,*[round(np.mean([r[x]for r in a]),4)for x in ('b','spread','sigma_b')],flush=True)
    save('synthetic',rows)
