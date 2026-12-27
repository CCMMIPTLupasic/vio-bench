from pathlib import Path
import os,sys,csv,cv2
from time import perf_counter
import numpy as np
from tools.native_joint import streaming,run_online,motion_bias,joint_packet
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
from ape_metric import score,independent
cv2.setNumThreads(1)
def load():
    with np.load('data/m3ed.npz') as z:
        a={k:z[k]for k in ('T','K','gt','lever','rates','stamps','acc','live')}
        a.update({k[5:]:z[k] for k in z if k.startswith('main_')})
        obs=z['obs'];q=np.load('data/stereo.npz')
        ok=np.repeat(z['keys'],np.diff(z['cuts']))+2<len(a['native'])
        assert np.max(q['check'][ok])<1.e-4
        if Path('data/local.npz').exists():
            loc=np.load('data/local.npz')
            obs=np.c_[obs,q['target'],loc['weight'],loc['cross'],loc['available'],np.full(len(obs),float(q['fb']))]
        a['obs']={k:obs[i:j].astype(float) for k,i,j in zip(z['keys'],z['cuts'][:-1],z['cuts'][1:])}
    return a
def publish(a,y):
    anchor=Anchor();anchor.scale=HorizonScale();out=[];k=0
    for at,head in zip(a['at'],a['head']):
        while k<len(y) and y[k,0]<=at:
            anchor.update(a['native'][k],y[k]);k+=2
        assert anchor.time==at
        out.append(anchor.apply(head[None])[0])
    return np.array(out)
def evaluate(a,mode,prefix=''):
    cv2.setRNGSeed(0)
    tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
    stream=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
    updates={}
    for end,m in a['edges'][tuning.bias_warmup-1::10]:
        if m>=10:
            b=a['pairs'][:m]
            updates[a['native'][end,0]]=motion_bias.fit_bias(b[:,0],b[:,1:])
    stream.course._observe=lambda native,image:updates.get(native[0])
    y=[];start=perf_counter()
    for i,x in enumerate(a['native']):
        if x[0]>a['at'][-1]:break
        if i==1:stream.joint.variant=mode
        y.extend(stream.push(x,a['projected'][i],None,lambda:a['obs'][i-2]))
    p=publish(a,np.array(y));dt=perf_counter()-start
    if mode=='base':np.testing.assert_allclose(p,a['live'],rtol=0.,atol=1.e-6)
    r=score(a,p);cnt,v=independent(a,p)
    assert cnt==r['paired']and abs(r['ape']-v)<1.e-6
    np.savez_compressed('ct/'+prefix+mode,path=p)
    print(prefix,mode,round(v,5),r['poses'],r['paired'],round(dt,2),flush=True)
    return dict(model=mode,seconds=dt,**r)
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    a=load()
    rows=[evaluate(a,m) for m in sys.argv[1:]]
    with open('results.csv','w')as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
