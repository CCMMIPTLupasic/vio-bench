from pathlib import Path
import os,sys,json
import numpy as np
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
sys.path.insert(0,os.environ['ROOT'])
from tools.native_joint import streaming,run_online,motion_bias,joint_packet
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
from base import save,read
from holdout import score,independent
import free_motion,anchor_scale,cv2
cv2.setNumThreads(1)
root=Path(os.environ.get('RAW','../twig-ablation-20261219/data'))
routes={'m3ed':(63.45581447888104,640),'summer':(29.44903153350192,640),'winter':(29.44903153350192,640),'rosario':(41.4640317848221,672)}
class Rural(anchor_scale.AnchorScale):
    def __init__(self,n,mode):
        super().__init__(*routes[n]);self.mode=mode;self.history=[]
    def common(self,K):
        x=(np.array([-.5,self.width-.5])-K[0,2])/K[0,0]
        edges=self.theta[0]+self.theta[1]*x
        if self.mode=='center':return self.theta[0]
        if self.mode=='lower':return min(edges)
        return float(np.clip(0.,min(edges),max(edges)))
    def step(self,joint,packet,gyro,rows):
        self.history.append([packet[0,0],*self.theta,self.common(joint.K),*self.cov.diagonal()])
        if rows is None or not len(rows):return joint.step(packet,gyro,rows)
        K,T,noise=joint.K,joint.T,joint.noise
        b,slope=self.theta
        calibration=rows.copy();calibration[:,6]-=(b+slope*(rows[:,2]-K[0,2])/K[0,0])/self.fb
        motion=rows.copy();motion[:,6]-=self.common(K)/self.fb
        if self.mode=='affine':motion=calibration
        assert np.min(calibration[:,6])>0. and np.min(motion[:,6])>0.
        start=joint.start.copy()
        result=joint.step(packet,gyro,motion)
        if joint.covariance is None:return result
        p=joint_packet.bridge(packet,gyro) if result[1][0] else packet
        for source in (calibration,motion):
            _,rat,px,epi=joint_packet.measure(p,source,K,T)
            keep,count=joint_packet._support(rat,px,epi,noise)
            if count>=noise.min_tracks:break
        else:return result
        gain=joint_packet._weighted_median(rat[keep],joint_packet._ray_weights(calibration[keep],K,noise.ray_power))
        weights=joint_packet._ray_weights(calibration,K,noise.ray_power)
        delta,self.cov=free_motion.fit(p,gyro,calibration,K,T,gain,start,noise,weights,self.cov,self.fb,'gain' if self.mode=='gain' else 'free')
        self.theta+=delta
        return result
def load(n,seq='main'):
    with np.load(root/'records'/f'{n}.npz')as z:
        a={k:z[k]for k in ('T','K','gt','lever','rates','stamps','acc')}
        a.update({k[len(seq)+1:]:z[k] for k in z if k.startswith(seq+'_')})
        obs=z['obs']
        a['obs']={k:obs[i:j] for k,i,j in zip(z['keys'],z['cuts'][:-1],z['cuts'][1:])}
    a['live']=np.load(root/'frozen'/f'{n}-{seq}-observer.npz')['p']
    return a
def publish(a,y):
    anchor=Anchor();anchor.scale=HorizonScale();out=[];k=0
    for at,head in zip(a['at'],a['head']):
        while k<len(y) and y[k,0]<=at:
            anchor.update(a['native'][k],y[k]);k+=2
        assert anchor.time==at
        out.append(anchor.apply(head[None])[0])
    return np.array(out)
def evaluate(n,a,mode,label='main'):
    cv2.setRNGSeed(0)
    tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
    stream=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
    updates={}
    for end,m in a['edges'][tuning.bias_warmup-1::10]:
        if m>=10:
            b=a['pairs'][:m]
            updates[a['native'][end,0]]=motion_bias.fit_bias(b[:,0],b[:,1:])
    stream.course._observe=lambda native,image:updates.get(native[0])
    state=Rural(n,mode);y=[];start=perf_counter()
    for i,x in enumerate(a['native']):
        if x[0]>a['at'][-1]:break
        if i==1 and mode!='base':
            raw=stream.joint
            class Proxy:
                def step(self,*args):return state.step(raw,*args)
                def __getattr__(self,key):return getattr(raw,key)
            stream.joint=Proxy()
        y.extend(stream.push(x,a['projected'][i],None,lambda:a['obs'][i-2].astype(float)))
    p=publish(a,np.array(y));dt=perf_counter()-start
    if mode=='base':
        np.testing.assert_allclose(p,a['live'],rtol=0.,atol=1.e-6)
    r=score(a,p);cnt,v=independent(a,p)
    assert cnt==r['paired']and abs(r['ape']-v)<1.e-6
    f=f'ct/{n}-{label}-{mode}'
    np.savez_compressed(f,path=p,history=np.array(state.history))
    save(f,[dict(route=n,model=mode,config=label,seconds=dt,**r)])
    print(n,label,mode,v,flush=True)
def task(n):
    a=load(n)
    for k in ['base','common','center','affine','gain','lower']:evaluate(n,a,k)
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:list(pool.map(task,routes))
