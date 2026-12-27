"""Re-evaluate KLT+IMU with the gyro-seeded optical bias observations retained.
Mode 'capture' needs the corresponding rectified frames. Default reads observations only.
The online timing fit uses unseeded PnP, separate from the gyro-seeded bias estimator.
"""
from reproduce import *
from fresh_run import streaming,TUNING,camera
from rig import motion_bias
from stream_clock import RelativeClock,optical_rotation
from scipy.spatial.transform import Rotation as R
import cv2,sys
cv2.setNumThreads(1)
def stream(n,online,capture=False):
    a=observations(n) if n!='sand2' else dict(np.load('held/sand2-data.npz'))
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    t=a['t'];T=a['T'];K=a['K'];s=a['stamps'];w=a['rates'];acc=a['acc']
    C=R.from_matrix(T[:3,:3])
    if online:
        filt=RelativeClock();trace=[]
        for i,(l,r)in enumerate(zip(t[:-1],t[1:])):
            trace.append(filt.value()[0])
            k=max(0,s.searchsorted(l-.016,'right')-1);m=s.searchsorted(r+.016)+1
            filt.observe(l,r,s[k:m],w[k:m],optical_rotation(K,C,obs[i//2],i%2))
        trace=np.array(trace)
        target=np.load(f'held/{n}-clock.npy') if n in NEW else np.load(f'clocks/{n}.npz')['pnp']
        np.testing.assert_allclose(trace,target[:,0],atol=1.e-9)
        # Match arithmetic order of original packet preintegration after verifying streaming.
        trace=delay(t,s,w,np.load(f'optical/{n}.npz')['pnp'][:,:3])[:,0]
        s,w,acc=retime(t,s,w,acc,trace)
    tag='online' if online else 'base'
    expected=stored(n,online) if n!='sand2' else dict(np.load(f'held/unlabeled-sand2-{tag}.npz'))
    init,ok=initialize(dict(t=t,T=T,K=K,stamps=s,rates=w),obs)
    np.testing.assert_allclose(init,expected['init'],atol=1.e-7)
    np.testing.assert_array_equal(ok,expected['valid'])
    state=streaming.PoseStream(T,K,s,w,acc,tuning=TUNING)
    fn=Path('bias_obs')/f'{n}-{tag}.npy'
    logs=np.full((len(t),3),np.inf)if capture else np.load(fn)
    used=np.zeros(len(t),bool)
    original=motion_bias.image_correction
    def load(i):
        if n in NEW:
            img=cv2.imread(f'external/frames/{n}/{i:05d}-0.png',0)
            if img is None:raise FileNotFoundError((n,i))
            return img
        return camera(n,i)
    def observation(i,j,k,g,v):
        assert j==i+2 and not used[i]
        used[i]=True
        if capture:
            q=original(load(i),load(j),k,g,v)
            logs[i]=np.nan if q is None else q
        assert not np.isinf(logs[i]).any()
        return logs[i].copy() if np.isfinite(logs[i]).all() else None
    motion_bias.image_correction=observation
    out=[]
    try:
        for i,x in enumerate(init):
            out.extend(state.push(x,x,i,lambda:obs[(i-2)//2]))
    finally:motion_bias.image_correction=original
    np.testing.assert_array_equal(used,~np.isinf(logs[:,0]))
    out=np.array(out)
    np.testing.assert_allclose(out,expected['base'],atol=1.e-6,rtol=0.)
    if capture:np.save(fn,logs)
    print(n,tag,len(out),used.sum(),np.max(np.abs(out-expected['base'])),flush=True)
if __name__=='__main__':
    Path('bias_obs').mkdir(exist_ok=True)
    for n in FOUR+SPOT+NEW:
        for mode in [False,True]:stream(n,mode,'capture'in sys.argv)
