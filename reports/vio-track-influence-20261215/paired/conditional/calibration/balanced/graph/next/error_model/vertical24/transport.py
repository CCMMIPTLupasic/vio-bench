"""Delay compensation via gyro transport of a velocity-compensated gravity observation."""
from recovery import *
from dataclasses import dataclass,asdict
def sat(d,cap):
    return d*np.minimum(1.,cap/np.maximum(norm(d),1.e-9))[:,None]
def base_obs(z,span,smooth):
    key=('gravity_obs',span,smooth)
    if key not in z['cache']:
        v,ok,s,m=window(z,span,smooth,'visual')
        g,good,_,_=window(z,span,smooth,'gyro')
        z['cache'][key]=(v,g,ok&good,s)
    return z['cache'][key]
@dataclass(frozen=True)
class Level:
    span:float=5.
    smooth:float=.5
    tau:float=15.
    limit:float=.05
    speed:float=3.
    high:float=1.
    high_sec:float=40.
    high_span:float=2.
    phase:float=1.
    phase_sec:float=5.
    fast_phase:float=0.
    gate:float=0.
    clip:str='norm'
    lag:float=0.
    def delta(self,z):
        t=z['t']
        u,g,ok,v=base_obs(z,self.span,self.smooth)
        ref=unit(np.cumsum(u*(ok*np.exp(-(t-t[0])/self.tau))[:,None],axis=0))
        w=1./(1.+(v/self.speed)**4)
        tilt=np.cross(u,ref)
        if self.clip=='norm':q=sat(tilt,self.limit)
        elif self.clip=='component':
            # Decompose along and across instantaneous travel without a planar assumption.
            p=z['y'][:,1:4];i=t.searchsorted(t-1.5)
            d=p-p[i];s=unit(np.cross(ref,d));f=np.cross(s,ref)
            q=s*np.clip(dot(tilt,s),-self.limit,self.limit)[:,None]+f*np.clip(dot(tilt,f),-self.limit,self.limit)[:,None]
            q[norm(s)<.99]=sat(tilt,self.limit)[norm(s)<.99]
        elif self.clip=='smooth':
            r=norm(tilt)/self.limit
            q=tilt*(np.tanh(r)/np.maximum(r,1.e-9))[:,None]
        else:raise KeyError(self.clip)
        lo=q*(w*ok)[:,None]
        sh,gh,valid,sv=base_obs(z,self.high_span,.8)
        avg=trend(t,sh,valid,self.high_sec,1.)
        high=sat(np.cross(sh,avg),.05)
        if self.lag>0.:
            high+=self.lag*sat(np.cross(gh,sh),.03)
        wh=(sv/self.speed)**4/(1.+(sv/self.speed)**4)
        hi=high*(wh*valid*self.high)[:,None]
        a,b,yes,_=base_obs(z,self.phase_sec,self.smooth)
        phase=sat(np.cross(b,a),.05)
        wp=self.phase*w+self.fast_phase*(1.-w)
        if self.gate>0.:wp=wp/(1.+(norm(phase)/self.gate)**2)
        return lo+hi+phase*(wp*yes)[:,None]
def settings():
    yield 'transport',Level()
    yield 'band',Level(phase=0.)
    yield 'no_band',Level(high=0.)
    yield 'proposed',Level(smooth=1.5,tau=5.,phase=0.)
    yield 'current_avg',Level(high=0.,phase=0.)
    for tau in [5.,15.]:
        for smooth in [.5,1.5]:
            for duration in [1.,2.,3.,5.,8.]:
                for weight in [.25,.5,1.,1.5]:
                    for fast in [0.,1.]:
                        opts=Level(tau=tau,smooth=smooth,phase=weight,phase_sec=duration,fast_phase=fast)
                        yield f'P-{tau:g}-{smooth:g}-{duration:g}-{weight:g}-{fast:g}',opts
    for limit in [.04,.05,.06,.08]:
        for clip in ['norm','component','smooth']:
            for lag in [0.,1.]:
                for phase in [0.,.5,1.]:
                    opts=Level(limit=limit,clip=clip,lag=lag,phase=phase)
                    yield f'cap-{limit:g}-{clip}-{lag:g}-{phase:g}',opts
def basic():
    rows=[];cfgs=list(settings())
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            a=load(n,v);z=prep(a)
            rows.extend([evaluate(a,a['y'],'current')])
            for tag,cfg in cfgs:
                y=rotate(z['y'],cfg.delta(z))
                rows.append(evaluate(a,y,tag))
            write('transport.csv',rows)
            print(v,n,flush=True)
if __name__=='__main__':basic()
