from setup_exp import *
from inject import injected
from contrast import compare
@dataclass(frozen=True)
class Policy:
    short:float=3.
    long:float=6.
    tau:float=45.
    prior:float=.05
    noise:float=.06
    mode:str='both'

class Matched:
    """Compare motion on two time scales. No scale estimate from stationary periods."""
    def __init__(self,cfg):
        self.cfg=cfg;self.buf=deque();self.trace=[]
    def solve(self,nodes,pairs):
        x,d,_,_=marginal(nodes,pairs)
        c=self.cfg
        n=nodes[-1];t=n.time
        if not self.buf or t-self.buf[-1].time>=1. or self.buf[-1].time<nodes[0].time:
            self.buf.clear();self.h=self.I=0.
            self.buf.extend(list(nodes)[:-1])
        dt=t-self.buf[-1].time
        self.buf.append(n)
        while t-self.buf[0].time>c.long:self.buf.popleft()
        if t-self.buf[0].time>=c.long*.8 and len(self.buf)>=5:
            pairs=[compare([u for u in self.buf if t-u.time<=s]) for s in (c.short,c.long)]
            def measure(v,f):
                # Signed relative correction and reliability of shared motion.
                m=.5*(v+f)
                energy=m@m
                err=f-v
                b=(err@m)/max(energy,1e-12)
                cross=err-b*m
                noise2=c.noise**2
                I=energy/(noise2+cross@cross)*energy/(energy+noise2)
                return b,I
            u,A=measure(*pairs[0]);v,B=measure(*pairs[1])
            b=(u+v)/2
            # Bounded innovation. Downweight nonpersistent changes across time scales.
            I=2*A*B/(A+B+1e-12)
            if c.mode=='long':b,I=v,B
            elif c.mode=='short':b,I=u,A
            elif c.mode=='same':b=np.sign(u)*min(abs(u),abs(v)) if u*v>0 else 0
            if c.mode in ('both','same'):
                I/=1+((u-v)/.10)**2
            I/=1+(b/.20)**2
            # Decay memory only when there is a usable velocity change.
            decay=np.exp(-dt/c.tau*min(1.,I/10))
            self.I=self.I*decay+I*dt/c.short
            self.h=self.h*decay+b*I*dt/c.short
        sd=1/np.sqrt(c.prior**-2+self.I)
        bias=self.h*sd**2
        y=x+d*bias
        self.trace.append([self.buf[0].time,t,np.nan,0.,bias,sd,self.I,self.h,x[-1,3],y[-1,3]])
        return y
def apply(a,cfg):
    import contrast
    with patch.object(contrast,'Contrast',Matched):return predict(a,cfg)
options={'agree':Policy(),'same':Policy(mode='same'),'long':Policy(mode='long'),'short':Policy(mode='short')}
def run_case(n):
    a=load(n);rows=[]
    base=e.score(a,np.load(here/'runs'/(n+'-observer.npz'))['p'])
    for tag,cfg in options.items():
        p,t=apply(a,cfg)
        r=evaluate(n,tag,p,a,t)
        for k in ('ape','along10','across10'):r['pct_'+k]=100*(r[k]/base[k]-1)
        rows.append(r);np.savez_compressed(out/(n+'-'+tag+'.npz'),p=p,trace=t)
        print(n,tag,'APE %.4f, change %+.2f%%, b %+.3f%%'%(r['ape'],r['pct_ape'],r['mean_bias']),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save(out/'coherent.csv',sum(pool.map(run_case,e.routes),[]))
