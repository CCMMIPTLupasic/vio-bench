"""Known calibration offset. Pure lateral translation and a static scene."""
import numpy as np
from tools.native_joint.rank_support import rank_support
from types import SimpleNamespace
from scipy.spatial.transform import Rotation
from tools.native_joint import joint_packet as jp
from tools.native_joint.conditional import _fit,margin
from tools.native_joint.test_packet_scale import K,trajectory
from validate_ct import save

def trial(seed,flow_sd,stereo_sd,steps=80,fitfun=_fit,bias=0.,speed=1.,width=None,masks=None):
    rng=np.random.default_rng(seed)
    p=trajectory(3)
    p[:,1]=speed*np.array([0.,.08,.16])
    gyro=Rotation.identity(3)
    model=SimpleNamespace(K=K,T=np.eye(4),noise=jp.PacketNoise(ray_power=1.,preferred_tracks=32,cross_track_px=1.2))
    fb=40.
    states={k:(np.zeros(2),np.eye(2)*.25)for k in ('raw','gauss','moment','quantile')}
    totals={k:[] for k in states}
    for t in range(steps):
        # d in [4,20] and fb=40. A lateral 0.08m step makes parallax numerically equal to d.
        n=512
        ii,jj=np.repeat(np.array([[0,1],[1,0],[1,2],[2,1]]),n//4,axis=0).T
        src=rng.uniform([40.,40.],[600.,360.],(n,2))
        d=rng.uniform(4.,20.,n)
        if width is not None:
            # Same 48 high-parallax points, same midpoint and motion, different depth spread.
            hi=np.arange(n)%128<12
            d=4.+(d-4.)/2.
            d[hi]=30.+width*(d[hi]-8.)/4.
        dest=src+rng.normal(0.,flow_sd,(n,2))
        dest[:,0]+=(ii-jj)*d*speed
        rho=(d+bias+stereo_sd*rng.standard_normal(n))/fb
        rows=np.column_stack([ii,jj,src,dest,rho])
        _,rat,px,epi=jp.measure(p,rows,K,np.eye(4))
        large,count=jp._support(rat,px,epi,model.noise)
        if masks is not None:masks.append(large.copy())
        gap=margin(large,rat,px,epi,model.noise)
        rng.choice(n,count,replace=False)  # match seeds of previous experiment
        for k in states:
            indices=np.flatnonzero(large)
            mu,C=states[k]
            z=rows[indices].copy()
            z[:,6]-=(mu[0]+mu[1]*(z[:,2]-K[0,2])/K[0,0])/fb
            _,rat,_,_=jp.measure(p,z,K,np.eye(4))
            gain=jp._weighted_median(rat,jp._ray_weights(z,K,1.))
            try:fit=fitfun(p,gyro,z,model,gain,fb,np.zeros(3),C,gap,k,sd=stereo_sd)
            except np.linalg.LinAlgError:continue
            if fit is None:continue
            delta,cov=fit
            states[k]=mu+delta,cov
            totals[k].append(np.std(d[indices]))
    return [dict(seed=seed,flow_sd=flow_sd,stereo_sd=stereo_sd,support=k,updates=len(totals[k]),spread=np.mean(totals[k]),b=mu[0],s=mu[1],sigma_b=np.sqrt(C[0,0])) for k,(mu,C) in states.items()]

from concurrent.futures import ProcessPoolExecutor
def case(c):
    bias,d=c
    results=[dict(bias=bias,**r)for seed in range(12)for r in trial(seed,.7,d,bias=bias)]
    for key in ('raw','gauss','moment','quantile'):
        x=np.array([r['b']for r in results if r['support']==key])
        print(bias,d,key,'avg/std/rmse',np.round([x.mean(),x.std(),np.sqrt(np.mean((x-bias)**2))],4),flush=True)
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        save('trials',sum(pool.map(case,[(b,d)for d in [0.,.5] for b in (0.,-.5,.5)]),[]))
