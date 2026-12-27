from pathlib import Path
import os,sys,csv
import numpy as np

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
sys.path.insert(0,os.environ.get('ROOT','.'))
from tools.native_joint import streaming,run_online,motion_bias,joint_packet
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
def save(name,rows):
    with open(name+'.csv','w') as stream:
        writer=csv.DictWriter(stream,rows[0]);writer.writeheader();writer.writerows(rows)
from ape_metric import score,independent
import cv2
cv2.setNumThreads(1)
root=Path(os.environ.get('RAW','../twig-ablation-20261219/data'))
routes={'m3ed':(63.45581447888104,640),'summer':(29.44903153350192,640),'winter':(29.44903153350192,640),'rosario':(41.4640317848221,672)}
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
def evaluate(n,a,mode,label='repo'):
    cv2.setRNGSeed(0)
    tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
    stream=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
    if mode in ('expect','sign','shrink'):
        from tools.native_joint.soft_disparity import SoftDisparity
        stream.disparity_bias=SoftDisparity(*routes[n],mode)
    updates={}
    for end,m in a['edges'][tuning.bias_warmup-1::10]:
        if m>=10:
            b=a['pairs'][:m]
            updates[a['native'][end,0]]=motion_bias.fit_bias(b[:,0],b[:,1:])
    stream.course._observe=lambda native,image:updates.get(native[0])
    if mode in ('observe','apply'):stream.enable_disparity_bias(*routes[n],mode)
    y=[];start=perf_counter()
    for i,x in enumerate(a['native']):
        if x[0]>a['at'][-1]:break
        if i==1 and mode!='base' and stream.disparity_bias is None:
            from tools.native_joint.joint_disparity import JointDisparity
            stream.joint.use_all=mode in ('allbase','alljoint')
            if mode!='allbase':
                stream.joint.model=JointDisparity(routes[n][0],'joint' if mode=='alljoint' else mode)
        y.extend(stream.push(x,a['projected'][i],None,lambda:a['obs'][i-2].astype(float)))
    p=publish(a,np.array(y));dt=perf_counter()-start
    if label=='repo' and mode in ('base','observe'):
        np.testing.assert_allclose(p,a['live'],rtol=0.,atol=1.e-6)
    if label=='repo' and mode=='apply':
        np.testing.assert_allclose(p,np.load(f'ct/{n}-main-common.npz')['path'],atol=1.e-6,rtol=0.)
    r=score(a,p);cnt,v=independent(a,p)
    assert cnt==r['paired']and abs(r['ape']-v)<1.e-6
    f=f'ct/{n}-{label}-{mode}'
    model=stream.joint.model
    extra={}
    if model is not None:
        extra['history']=np.array(model.history)
        r.update(attempts=model.attempts,accepted=len(model.history),invalid=model.invalid)
    np.savez_compressed(f,path=p,**extra,**(stream.disparity_bias.summary(a['K']) if stream.disparity_bias else {}))
    save(f,[dict(route=n,model=mode,config=label,seconds=dt,**r)])
    print(n,label,mode,v,flush=True)
def task(n):
    a=load(n)
    for k in ['base','observe','apply']:evaluate(n,a,k)
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:list(pool.map(task,routes))
