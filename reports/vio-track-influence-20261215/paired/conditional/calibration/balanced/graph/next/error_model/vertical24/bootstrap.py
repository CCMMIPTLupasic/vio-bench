"""Empirical packet stability, conditional on inliers and the current priors.
Each draw reweights grid blocks, preserving the original sum of weights.
No transfer of nuisance states between draws.
"""
from common import *
from tools.native_joint import joint_packet as joint
from run_stream import replay
from score import load as raw
import sys,time,cv2

def bootstrap(n,v,repeats=128,cell=48):
    a=raw(n,v);base=load(n,v)
    rng=np.random.default_rng(9482+100*routes.index(n)+int(v=='wide'))
    orig=joint._solve;step=joint.JointStepper.step
    obs=[None];out=[];sample=[];grid=[]
    def record(packet,gyro,rows,K,T,gain,start,noise,weights=None):
        x=orig(packet,gyro,rows,K,T,gain,start,noise,weights)
        w=np.ones(len(rows)) if weights is None else weights
        mid=((rows[:,2:4]+rows[:,4:6])*.5//cell).astype(int)
        idx=np.unique(mid,axis=0,return_inverse=True)[1].ravel()
        draws=rng.exponential(1.,(repeats,idx.max()+1))[:,idx]*w
        draws*=w.sum()/draws.sum(1,keepdims=True)
        result=np.stack([orig(packet,gyro,rows,K,T,gain,start,noise,u) for u in draws])
        obs[0]=(np.cov(result.T),np.mean(result,0)-x,idx.max()+1)
        return x
    def collect(self,packet,gyro,rows):
        obs[0]=None
        p,h=step(self,packet,gyro,rows)
        V,m,c=obs[0] if obs[0] and h[3]>0 else (np.full((10,10),np.nan),np.full(10,np.nan),0)
        out.append(V);sample.append(m);grid.append(c)
        return p,h
    joint._solve=record;joint.JointStepper.step=collect
    try:p,y,_=replay(a,'balanced-turn-check')
    finally:joint._solve=orig;joint.JointStepper.step=step
    np.testing.assert_allclose(p,base['p'],atol=2.e-7,rtol=0.)
    np.testing.assert_array_equal(np.isfinite(np.array(out)[:,9,9]),np.isfinite(base['cov'][:,9,9]))
    return dict(cov=out,bias=sample,cells=grid,repeats=repeats,cell=cell)

if __name__=='__main__':
    cv2.setNumThreads(1)
    repeats=int(sys.argv[1]) if len(sys.argv)>1 else 128
    for v in ['main','wide']:
        for n in routes:
            path=root/f'{n}-{v}-boot{repeats}.npz'
            if path.exists():continue
            t=time.perf_counter();res=bootstrap(n,v,repeats)
            np.savez_compressed(path,**res)
            print(n,v,'time',round(time.perf_counter()-t,1),'packets',sum(np.array(res['cells'])>0),flush=True)
