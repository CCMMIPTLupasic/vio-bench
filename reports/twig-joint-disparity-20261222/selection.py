"""Crossed controls, all four fits see the same packets and cannot change the path."""
from validate_ct import *
from tools.native_joint import disparity_bias as db
from tools.native_joint.joint_disparity import JointDisparity
from unittest.mock import patch

class Shadow:
    def __init__(self,fb):
        self.fb=fb
        self.models={(support,motion):JointDisparity(fb,'joint')
                     for support in ('all','selected','angle','px','threshold','random','random2','random3','random4','random5') for motion in ('gain',)}
        self.log=[]
    def step(self,joint,packet,gyro,rows):
        K,T,noise=joint.K,joint.T,joint.noise
        start=joint.start.copy()
        result=joint.step(packet,gyro,rows)
        if joint.covariance is None:return result
        p=joint_packet.bridge(packet,gyro) if result[1][0] else packet
        _,ratio,px,epi=joint_packet.measure(p,rows,K,T)
        keep,count=joint_packet._support(ratio,px,epi,noise)
        assert count>=noise.min_tracks
        if len(np.unique(np.min(rows[keep,:2],axis=1)))<2:return result
        from copy import deepcopy
        candidates=deepcopy(self.models)
        batch=[]
        for (support,motion),state in candidates.items():
            calibrated=state.predict(rows,K)
            if len(calibrated)!=len(rows):return result
            _,rat,_,_=joint_packet.measure(p,calibrated,K,T)
            gain=joint_packet._weighted_median(rat[keep],joint_packet._ray_weights(rows[keep],K,noise.ray_power))
            good=(ratio>.3)&(ratio<3)&(epi<noise.cross_track_px)
            threshold=good&(px>noise.parallax)
            random=np.random.default_rng(6*(len(self.log)//len(self.models)) + 100000*int(support[-1]) if support[-1].isdigit() else 6*(len(self.log)//len(self.models))).choice(len(rows),size=count,replace=False)
            subsets=dict(all=slice(None),selected=keep,angle=good,px=px>noise.parallax,threshold=threshold,random=random)
            used=calibrated[random if support.startswith('random') else subsets[support]]
            if motion=='free':
                try:fit=db._fit(p,gyro,used,joint,gain,self.fb,start,state.cov)
                except np.linalg.LinAlgError:return result
                if fit is None:return result
                delta,state.cov=fit
                state.mu+=delta
            else:
                joint_packet._solve(p,gyro,used,K,T,gain,start,noise,joint_packet._ray_weights(used,K,noise.ray_power),normal_out=np.empty((10,10)),model=state)
                state.accept()
            batch.append(dict(t=p[0,0],support=support,motion=motion,b=state.mu[0],s=state.mu[1],
                                 sd=np.sqrt(state.cov[0,0]),n=len(used)))
        for m in candidates.values():m.history.clear()
        self.models=candidates
        self.log.extend(batch)
        return result

def diagnose(n):
    stream_init=streaming.PoseStream.__init__
    state=Shadow(routes[n][0])
    def init(stream,*args,**kwargs):
        stream_init(stream,*args,**kwargs)
        stream.disparity_bias=state
    state.summary=lambda K:{}
    with patch.object(streaming.PoseStream,'__init__',init):
        evaluate(n,load(n),'base','controls')
    np.testing.assert_array_equal(np.load(f'ct/{n}-controls-base.npz')['path'],np.load(f'ct/{n}-repo-base.npz')['path'])
    save(f'ct/{n}-selection',state.log)
    for k in state.models:
        sub=[r for r in state.log if (r['support'],r['motion'])==k]
        print(n,k,len(sub),sub[-1],flush=True)

if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(diagnose,routes))
