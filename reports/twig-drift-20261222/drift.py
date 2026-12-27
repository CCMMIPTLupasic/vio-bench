"""Predictive check of an additive and a rate-dependent disagreement, not sensor calibration."""
from bias_stress import inject
from stress import policy
from blend import *
def design(rows):
    x=np.array([[float(r[k])/float(r['dt'])for k in ('diff','turn')] for r in rows])
    return np.c_[np.ones(len(x)),x[:,1]],x[:,0]
def fit_prior(names):
    params=[];X=[];res=[]
    for n in names:
        a,y=design([r for r in read('signals/'+n+'.csv')if float(r['speed'])>=.5])
        beta=np.linalg.lstsq(a,y,rcond=None)[0];params.append(beta)
        X.append(a);res.extend(y-a@beta)
    X=np.vstack(X)
    s=np.dot(res,res)/(len(X)-2*len(names))
    # Unit-information alternative. Narrow hypothesis uses between-log scatter.
    S0=np.cov(np.array(params).T)
    S1=S0+s*np.linalg.inv(X.T@X/len(X))
    return dict(mean=np.mean(params,0).tolist(),narrow=S0.tolist(),wide=S1.tolist(),variance=s)
def quality(rows,c):
    X,y=design(rows);y-=X@np.array(c['mean'])
    S=np.array([c['narrow'],c['wide']]);P=np.linalg.inv(S)
    a=np.linalg.slogdet(P)[1]
    info=np.zeros((2,2));rhs=np.zeros(2);weights=[];estimates=[]
    for r,x,z in zip(rows,X,y):
        if float(r['speed'])>=.5:
            info+=np.outer(x,x)/c['variance'];rhs+=x*z/c['variance']
        J=P+info;B=np.einsum('ijk,k->ij',np.linalg.inv(J),rhs)
        log=.5*(a-np.linalg.slogdet(J)[1]+B@rhs)
        weights.append(np.exp(log[0]-np.logaddexp(*log)))
        estimates.append(B[1]+c['mean'])
    return np.array(weights),np.array(estimates)
def options(rows,c):
    p,dg,dv=policy(rows)
    q,beta=quality(rows,c);angles=dg+dv;cum=np.cumsum(angles)
    return dict(visual=p*angles,reset=np.diff(p*cum,prepend=0.),drift=q*angles,guarded=q*p*angles,
        revised=np.diff(q*np.cumsum(p*angles),prepend=0.),joint=np.diff(p*q*cum,prepend=0.))
def trial(n):
    w=Replay(n,[421]);c=json.load(open('prior.json'))
    rows=read('signals/'+n+'.csv')
    for b,f in [(0,0),(.1,0),(-.1,0),(0,.01),(0,-.01)]:
        if b or f:
            if n not in FOUR:continue
            rows=inputs(n,w.ref,w.b,w.K,w.T,inject(w,b,f))
        q,B=quality(rows,c)
        for tag,d in options(rows,c).items():
            if tag=='visual':continue
            if (b or f) and tag in ['reset','drift']:continue
            w.evaluate(tag,spin(w.b,rows,d))
            r=w.results[-1]
            r.update(bias=b,factor=f,percent=100*(r['ape']/w.expected[421]-1),mean=q.mean(),last=q[-1],offset=B[-1,0],rate=B[-1,1])
        save('trace/'+n+'-drift.csv',w.results)
    return w.results
if __name__=='__main__':
    c=fit_prior(CAL);json.dump(c,open('prior.json','w'),indent=2)
    for n in ALL:
        a=read('signals/'+n+'.csv')
        q,B=quality(a,c);print(n,np.round([q.mean(),q[-1],*B[-1]],5),flush=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('drift.csv',sum(pool.map(trial,['sand','ponds','m3ed','city']+ALL[4:]),[]))
