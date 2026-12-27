"""Estimate the gravity direction at the current exposure using the gyro."""
from transport import *
@dataclass(frozen=True)
class Blend:
    span:float=5.
    smooth:float=.5
    tau:float=15.
    limit:float=.05
    speed:float=3.
    high:float=1.
    high_sec:float=40.
    high_span:float=2.
    phase:float=.5
    fast_sec:float=5.
    fast_phase:float=1.
    atten:float=0.
    def delta(self,z):
        t=z['t']
        u,g,ok,v=base_obs(z,self.span,self.smooth)
        # Interpolate before computing the reference and bounding the rotation.
        q=unit(u+self.phase*(g-u))
        ref=unit(np.cumsum(q*(ok*np.exp(-(t-t[0])/self.tau))[:,None],axis=0))
        w=1./(1.+(v/self.speed)**4)
        slow=sat(np.cross(q,ref),self.limit)*(w*ok)[:,None]
        sh,_,valid,sv=base_obs(z,self.high_span,.8)
        avg=trend(t,sh,valid,self.high_sec,1.)
        high=np.cross(sh,avg)*self.high
        a,b,yes,_=base_obs(z,self.fast_sec,self.smooth)
        d=np.cross(b,a)
        if self.atten:d=d/(1.+(norm(d)/self.atten)**2)[:,None]
        high+=d*(yes*self.fast_phase)[:,None]
        wh=(sv/self.speed)**4/(1.+(sv/self.speed)**4)
        return slow+sat(high,.05)*(wh*valid)[:,None]
def suite():
    yield 'orig',Blend(phase=0.,fast_phase=0.,high=0.)
    yield 'proposed',Blend(phase=0.,tau=5.,smooth=1.5,fast_phase=0.)
    yield 'mix',Blend(tau=5.,smooth=1.5)
    for tau in (5.,15.):
        for smooth in (.5,1.5):
            for phase in (0.,.25,.5,1.):
                for fast in (1.,3.,5.,8.,12.,16.):
                    for strength in (.5,1.):
                        yield f'c{tau:g}-{smooth:g}-{phase:g}-{fast:g}-{strength:g}',Blend(tau=tau,smooth=smooth,phase=phase,fast_sec=fast,fast_phase=strength)
def runbasic():
    rows=[]
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            a=load(n,v);z=prep(a)
            rows.extend([evaluate(a,a['y'],'current')])
            for tag,cfg in suite():rows.append(evaluate(a,rotate(z['y'],cfg.delta(z)),tag))
            print(n,v,flush=True)
            write('complement.csv',rows)
if __name__=='__main__':runbasic()
