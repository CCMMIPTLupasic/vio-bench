"""A second scale measurement, using low frequency changes of velocity.

This is a heuristic fusion: velocity increments and this statistic share sensors.
The weights are not a calibrated probability model.
"""
from replay import *
from scale_bias import marginal
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class Params:
    span:float=3.
    tau:float=30.
    sd:float=.05
    noise:float=.10

def compare(nodes):
    # Quadratic test vector orthogonal to constant and linear-in-time signals.
    # This removes initial velocity, constant gravity and constant world bias.
    t=np.array([n.time for n in nodes])
    t-=t.mean()
    w=t*t;w-=w.mean();w-=t*(np.dot(t,w)/np.dot(t,t))
    w/=np.sum(abs(w))*.5
    v=np.einsum('i,ij->j',w,np.array([n.velocity for n in nodes]))
    f=np.einsum('i,ij->j',w,np.array([n.force_mean for n in nodes]))
    return v,f
class Contrast:
    def __init__(self,cfg):
        self.cfg=cfg
        self.buf=deque()
        self.trace=[]
        self.h=self.I=0.
    def solve(self,nodes,pairs):
        x,d,_,_=marginal(nodes,pairs)
        n=nodes[-1];t=n.time; span=self.cfg.span
        if not self.buf or t-self.buf[-1].time>=1.:
            self.buf.clear();self.h=self.I=0.
            self.buf.extend(list(nodes)[:-1])
        dt=t-self.buf[-1].time
        self.buf.append(n)
        while t-self.buf[0].time>span:self.buf.popleft()
        a=np.exp(-dt/self.cfg.tau)
        self.h*=a;self.I*=a
        if len(self.buf)>=5 and t-self.buf[0].time>=span*.8:
            v,f=compare(self.buf)
            # Symmetric relative scale difference; no update in uniform motion.
            m=.5*(v+f)
            norm2=np.dot(m,m)
            noise=self.cfg.noise
            residual=f-v
            trust=norm2/(norm2+noise**2)
            wt=dt/span*trust/(noise**2+np.dot(residual,residual))
            self.I+=wt*norm2
            self.h+=wt*np.dot(m,residual)
        sd=1/np.sqrt(self.cfg.sd**-2+self.I)
        bias=self.h*sd**2
        y=x+d*bias
        self.trace.append([self.buf[0].time,t,np.nan,0.,bias,sd,self.I,self.h,x[-1,3],y[-1,3]])
        return y

def predict(a,cfg):
    orig=vw._node
    def remember(t,q,g,v,f,c,k):
        return with_prior(orig(t,q,g,v,f,c,k),c,k)
    model=Contrast(cfg)
    with patch.object(vw,'_node',remember),patch.object(vw,'_solve',model.solve):
        p=e.window({k:a[k] for k in ('stamps','acc','native','at','head','post','gyro','cov','log')},'B0')
    return p,np.array(model.trace)
tests={'smooth3':Params(),'smooth6':Params(span=6.),'smooth6wide':Params(span=6.,sd=.10)}
def run_extra(n):
    rows=[];a=load(n)
    base=e.score(a,np.load(here/'runs'/(n+'-observer.npz'))['p'])
    for tag,cfg in tests.items():
        p,t=predict(a,cfg)
        r=evaluate(n,tag,p,a,t)
        for k in ('ape','along10','across10'):r['pct_'+k]=100*(r[k]/base[k]-1)
        rows.append(r)
        np.savez_compressed(here/'runs'/(n+'-'+tag+'.npz'),p=p,trace=t)
        print(n,tag,'APE %.4f, change %+.2f%%, b %+.3f%%'%(r['ape'],r['pct_ape'],r['mean_bias']),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(pool.map(run_extra,e.routes),[])
    save('contrast.csv',rows)
