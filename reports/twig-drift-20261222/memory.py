"""Model systematic gyro minus TWIG disagreement and its accumulated effect.
Angles in degrees, time in seconds. No future measurements."""
from drift import quality
from stress import policy
from bias_stress import inject
from blend import *
def posterior(rows,prior,active,source,mode):
    # State [b,k,I]. I is integrated bias in active correction since the first anchor.
    # A model bank allows unknown random-walk diffusion, including exactly constant bias.
    steps=np.array([0.]if mode=='fixed'else [0.]+[2.**(-j)for j in range(12)])
    D=np.array(prior['narrow'])
    P=np.zeros((len(steps),3,3));P[:,:2,:2]=D
    mu=np.zeros((len(steps),3));lp=np.zeros(len(steps))
    noise=prior['variance'];out=[];times=[]
    for r,a,z in zip(rows,active,source):
        dt=float(r['dt']);x=np.array([1.,float(r['turn'])/dt,0.])
        P[:,:2,:2]+=steps[:,None,None]*dt*D
        F=np.eye(3);F[2]+=a*dt*x
        P=F@P@F.T
        mu=mu@F.T
        if float(r['speed'])>=.5:
            pred=mu@x;res=z/dt-pred
            U=P@x;S=U@x+noise
            lp-=.5*(np.log(S)+res*res/S)
            mu+=U*(res/S)[:,None]
            P-=np.einsum('ij,ik,i->ijk',U,U,1./S)
        prob=np.exp(lp-logsumexp(lp))
        out.append(prob@mu[:,2]);times.append(prob@steps)
    return np.array(out),np.array(times)
def sequence(rows):
    c=json.load(open('prior.json'));p,g,v=policy(rows);q,_=quality(rows,c)
    m=p*q
    z=np.array([float(r['diff'])+gain_c*float(r['turn'])for r in rows])
    # If both sensors are shifted, k*visual + (1-k)*gyro responds to (1-k) of gyro drift.
    fit=json.load(open('fit.json'))['far']
    w=np.array([1.-predict(float(r['far'])-fit['c']*float(r['turn']),fit,'mixture') if np.isfinite(float(r['far']))and float(r['speed'])>=.5 else 0. for r in rows])
    corr=m*(g+v)
    out={}
    for mode in ('fixed','adaptive'):
        b,_=posterior(rows,c,m*w,z,mode)
        out[mode]=np.diff(np.cumsum(corr)-b,prepend=0.)
    # Joint marginalization of the entire gyro-to-base offset is an additional control.
    b,_=posterior(rows,c,m*(g!=0),z,'adaptive')
    out['full']=np.diff(np.cumsum(corr)-b,prepend=0.)
    return out
gain_c=json.load(open('fit.json'))['far']['c']
def test_case(n):
    w=Replay(n,[421])
    for bias,f in [(0,0),(.05,0),(-.05,0),(0,.005),(0,-.005)]:
        if n not in FOUR and (bias or f):continue
        raw=inject(w,bias,f);raw[:len(raw)//3]=w.raw[:len(raw)//3]
        rows=inputs(n,w.ref,w.b,w.K,w.T,raw)
        for tag,d in sequence(rows).items():
            w.evaluate(tag,spin(w.b,rows,d));r=w.results[-1]
            r.update(bias=bias,factor=f,pct=100*(r['ape']/w.expected[421]-1))
        save('trace/'+n+'-memory.csv',w.results)
    return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('memory.csv',sum(pool.map(test_case,['sand','ponds','m3ed','city']+ALL[4:]),[]))
