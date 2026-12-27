"""Re-estimate KLT translations, online image motion bias and two-step joint window from cached matches."""
from signals import *
from rig import streaming
from translation import initialize
from time import perf_counter
import cv2,json
cv2.setNumThreads(1)
FRAMES=Path(os.environ.get('TWIG_FRAMES','../twig-scale-night-20261221/frames'))
TUNING=streaming.StreamTuning(**json.load(open('tuning.json')))
def camera(n,i):
    a=cv2.imread(str(FRAMES/n/f'{i:05d}-0.png'),0)
    if a is None:raise FileNotFoundError((n,i))
    return a
def fresh(n,opt,delay=0.,rot=None,start=0,mode='both',savepath='rebuild',perturb=None):
    begin=perf_counter()
    a=data(n)
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    t=a['t'];k=2*int((len(t)-1)*start/2)
    a['t']=t[k:];obs=obs[k//2:]
    if perturb is not None:perturb(a)
    if rot is not None:a['rates']=R.from_rotvec(np.deg2rad(rot)).apply(a['rates'])
    if mode=='both':
        a['stamps']=a['stamps']-delay
        if a['stamps'][0]>a['t'][0]:
            assert a['stamps'][0]-a['t'][0]<.02
            a['stamps']=np.r_[a['t'][0],a['stamps']]
            for key in ('rates','acc'):a[key]=np.vstack([a[key][0],a[key]])
    else:
        s=a['stamps'];w=a['rates']
        a['rates']=np.column_stack([np.interp(s+delay,s,x)for x in w.T])
    init,ok=initialize(a,obs)
    state=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=TUNING)
    out=[];bias=[];raw=[];gy=[];cov=[];scale=[]
    orig=state._window_row
    def capture(row,g,valid,gain=1.,**kw):
        raw.append(row.copy());gy.append(np.r_[g,float(valid)])
        if len(raw)>1 and len(raw)%2==1:
            Q=state.joint.covariance
            cov.append(Q.copy()if Q is not None else np.full((10,10),np.nan))
            scale.append(gain)
        return orig(row,g,valid,gain,**kw)
    state._window_row=capture
    for i,x in enumerate(init):
        out.extend(state.push(x,x,camera(n,i+k),lambda:obs[(i-2)//2]))
        bias.append(state.course.bias.copy())
    assert len(out)==len(init)
    z=dict(init=init,valid=ok,base=np.array(out),bias=np.array(bias),pre=np.array(raw),gyro=np.array(gy),cov=np.stack(cov),gain=np.array(scale))
    if opt=='base'and n in CAL:
        np.testing.assert_allclose(z['base'],a['pre'],atol=1.e-6,rtol=0.)
    # Score after completing all frames.
    a['lever']=np.zeros(3);a['live']=init
    res=dict(route=n,model=opt,start=start,delay=delay,coverage=float(ok.mean()),**score(a,z['base']))
    nmatch,ape=independent(a,z['base'])
    assert nmatch==res['paired']and abs(ape-res['ape'])<1.e-6
    name=Path(savepath)/f'{n}-{opt}'
    if savepath:
        np.savez_compressed(str(name)+'.npz',**z)
        save(str(name)+'.csv',[res])
    print(n,opt,round(res['ape'],5),round(perf_counter()-begin,2),flush=True)
    return res
if __name__=='__main__':fresh('long','base')
