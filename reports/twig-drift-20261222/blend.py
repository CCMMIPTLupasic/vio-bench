"""Empirical Bayes regression from independent calibration sequences. All angles here are degrees."""
from observe import *
import json
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize_scalar
def student(x):
    def fit(df):
        S=x.T@x/len(x)
        for _ in range(200):
            q=np.einsum('ij,jk,ik->i',x,np.linalg.inv(S),x)
            w=(df+2)/(df+q)
            C=np.einsum('ij,ik,i->jk',x,x,w)/len(x)
            change=np.linalg.norm(C-S)/np.linalg.norm(S)
            S=C
            if change<1.e-9:break
        q=np.einsum('ij,jk,ik->i',x,np.linalg.inv(S),x)
        log=gammaln((df+2)/2)-gammaln(df/2)-np.log(df*np.pi)-.5*np.linalg.slogdet(S)[1]-.5*(df+2)*np.log1p(q/df)
        return -np.mean(log),S
    result=minimize_scalar(lambda z:fit(np.exp(z))[0],bounds=(-3,6),method='bounded')
    df=np.exp(result.x);S=fit(df)[1]
    return dict(df=df,g=-S[0,1]/S[1,1],shape=S.tolist())
def mixture(x):
    best=None
    for quantile in (.5,.85,.95):
        mask=abs(x[:,1])>np.quantile(abs(x[:,1]),quantile)
        w=np.array([~mask,mask],float)
        for _ in range(400):
            total=w.sum(1);prob=total/len(x)
            S=np.einsum('ij,ik,ni->njk',x,x,w)/total[:,None,None]
            q=np.einsum('ij,njk,ik->ni',x,np.linalg.inv(S),x)
            log=np.log(prob[:,None])-.5*(np.linalg.slogdet(S)[1][:,None]+q)
            norm=logsumexp(log,axis=0)
            p=np.exp(log-norm)
            if np.max(abs(p-w))<1.e-9:break
            w=p
        if best is None or norm.mean()>best[0]:best=(norm.mean(),S,prob)
    _,S,prob=best
    return dict(cov=S.tolist(),prob=prob.tolist())
def calibrate(names,tag,c):
    gy,_,_,d,turn,*_=matrix(names,tag,True)
    y=gy+c*turn;x=d-c*turn;z=np.column_stack([y,x])
    return dict(c=c,student=student(z),mixture=mixture(z),linear=-y@x/(x@x),count=len(x))
def predict(d,fit,model):
    if model=='gyro':return 0.
    if model=='student':return fit['student']['g']
    if model=='linear':return fit['linear']
    if model=='mixture':
        S=np.array(fit['mixture']['cov']);prior=np.array(fit['mixture']['prob'])
        v=S[:,1,1];log=np.log(prior)-.5*(np.log(v)+d*d/v)
        w=np.exp(log-logsumexp(log))
        return -w@(S[:,0,1]/v)
    raise ValueError(model)
def change(r,tag,fit,model):
    v=float(r[tag]);prior=fit['c']*float(r['turn'])
    if float(r['speed'])<.5 or not np.isfinite(v):return 0.
    return float(r['diff'])+prior+predict(v-prior,fit,model)*(v-prior)
def spin(b,rows,delta):
    x=np.zeros((len(b),3))
    for r,v in zip(rows,delta):
        x[int(r['j'])]=np.deg2rad(v)*np.array([float(r[k])for k in ('ux','uy','uz')])
    return rotate(b,chain(x[1:]))
def modelname(tag,model):return tag+'_'+model
def test(n):
    w=Replay(n);w.evaluate('base');rows=read('signals/'+n+'.csv')
    fits=json.load(open('fit.json'))
    results={}
    for tag in ('far','all'):
        for model in ['gyro','student','mixture','linear']:
            name=modelname(tag,model)
            delta=np.array([change(r,tag,fits[tag],model)for r in rows])
            w.evaluate(name,spin(w.b,rows,delta))
            results[name]=delta
            save('trace/'+n+'-blend.csv',w.results)
    np.savez_compressed('trace/'+n+'-blend.npz',**results)
    return w.results
if __name__=='__main__':
    fits={k:calibrate(CAL,k,gain())for k in ('far','all')}
    with open('fit.json','w')as f:json.dump(fits,f,indent=2)
    for k,m in fits.items():print(k,m['linear'],m['student'],[predict(d,m,'mixture')for d in (0.,.05,.1,.2,.3)],flush=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('blend.csv',sum(pool.map(test,['sand','ponds','m3ed','city']),[]))
