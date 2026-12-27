from kinematic import *
from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class Vertical:
    # Pilot defaults frozen before perturbation tests.
    smooth:float=1.5
    tau:float=5.
    strength:float=1.
    span:float=2.
    reference:float=40.
    cap:float=.05
    speed:float=3.
    high_speed:float=3.
    def delta(self,z):
        d=solve(z,span=5.,smooth=self.smooth,frame='visual',integral='avg',tau=self.tau,cap=self.cap,speed=self.speed)
        if self.strength:
            d+=local(z,span=self.span,reference=self.reference,strength=self.strength,mode='local',speed=self.high_speed)
        return d
@dataclass(frozen=True)
class Metric:
    sigma:float=.03
    sv:float=.02
    sg:float=.2
    sa:float=.12
    robust:float=4.
    unc:float=1.
    miss:float=1.
    pos:float=0.
    rel:float=0.
    def estimate(self,r):
        return fit(r,**asdict(self))

def prior(a,r,mode):
    r=r.copy();sig=r[:,15];ok=np.isfinite(a['cov'][:,9,9])
    if mode=='h':return r
    if mode=='fixed':sig[:]=.012
    elif mode=='available':sig[ok]=.012
    elif mode=='count':sig[ok]=.012*np.sqrt(48./r[ok,16])
    elif mode=='usable':sig[~ok]=.012
    elif mode=='zero':sig[~ok]=0.
    elif mode=='past':
        # Negative control: use uncertainty measured 10 packets earlier on valid packets only.
        idx=np.flatnonzero(ok);sig[idx]=np.r_[np.full(10,.012),sig[idx]][:len(idx)]
    elif mode=='grid':
        b=np.load(root/f"{a['ds']}-{a['variant']}-boot128.npz")
        sig[ok]=np.sqrt(b['cov'][ok,9,9])*2.5/np.maximum(a['log'][ok,1],.3)
    else:raise KeyError(mode)
    return r
def combined(a,vertical=Vertical(),metric=Metric(),mode='h',axis='post'):
    if vertical is None:y=a['y']
    else:y=rotate(a['post'],vertical.delta(prep(a)))
    if metric is None:return y
    r=prior(a,data(a,y if axis=='corrected' else None),mode)
    sc=scales(r,metric.estimate(r))
    if mode=='zero':sc[np.repeat(r[:,15]==0.,2)]=1.
    return scaled(y,sc)
def candidates():
    yield 'current',None,None,'h','post'
    yield 'tilt',Vertical(),None,'h','post'
    yield 'metric',None,Metric(),'h','post'
    yield 'both',Vertical(),Metric(),'h','post'
    yield 'both_rot',Vertical(),Metric(),'h','corrected'
    yield 'slow',Vertical(strength=0.),None,'h','post'
    for mode in ['fixed','available','count','usable','zero','past','grid']:
        yield mode,Vertical(),Metric(),mode,'post'
def run():
    rows=[]
    for v in ['main','wide']:
        for n in routes:
            a=load(n,v)
            for tag,vert,met,mode,ax in candidates():
                if mode=='grid' and not (root/f'{n}-{v}-boot128.npz').exists():continue
                y=combined(a,vert,met,mode,ax)
                rows.append(evaluate(a,y,tag))
    write('combine.csv',rows)
if __name__=='__main__':run()
