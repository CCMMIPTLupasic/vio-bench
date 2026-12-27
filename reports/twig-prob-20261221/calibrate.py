"""Fit error laws on the six calibration runs only. Units deg/s, seconds."""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm,laplace,t as student
from scipy.special import expit
from scipy.optimize import brentq
from inspect_errors import CAL,ROUTES,load_obs,value,save

def features(o):
    # conditional scales of gyro error and visual innovation
    return np.stack((np.ones_like(o['sigma']),o['sigma'],o['rev'],o['repro']),axis=-1)
def mixlog(err,sd,p,r):
    return np.logaddexp(np.log1p(-p)+norm.logpdf(err,scale=sd),np.log(p)+norm.logpdf(err,scale=sd*r))
def fit():
    train=[load_obs(n) for n in CAL]
    k=value()
    E=[];bias=[];gyro=[];V=[];X=[];J=[];Z=[];T=[];slopes=[]
    for o in train:
        y=k*o['omega']-o['truth']
        mask=np.isfinite(y)
        bias.append(np.nanmedian(y))
        e=y-bias[-1]
        gyro.extend(e[mask]);J.extend(o['jitter'][mask])
        look=mask&np.isfinite(o['z'])
        E.extend(e[look]);V.extend(o['z'][look]-o['truth'][look]);X.extend(features(o)[look])
        slopes.append(np.polyfit(o['omega'][mask],o['truth'][mask],1)[0])
    E,V,X,gyro,J=map(np.asarray,(E,V,X,gyro,J))
    def gyro_loss(x):
        s=np.hypot(np.exp(x[0]),np.exp(x[1])*J)
        return np.mean(np.log(s)+.5*(gyro/s)**2)
    a=minimize(gyro_loss,np.log([.08,.002]),method='L-BFGS-B')
    def law(x):
        return x[0],x[1],np.exp(x[2:6]),expit(x[6]),1.+np.exp(x[7])
    def loss(x):
        mu,share,c,p,r=law(x)
        return -mixlog(V-mu-share*E,np.linalg.norm(X*c,axis=1),p,r).mean()
    z=minimize(loss,[.05,.5,*np.log([.06,.3,.2,.08]),-2.,1.5],method='L-BFGS-B',
        bounds=[(-1.,1.),(0.,1.)]+[(-12.,2.)]*4+[(-8.,0.),(-3.,6.)])
    assert z.success and a.success
    mu,share,c,p,r=law(z.x)
    d=dict(mu=mu,share=share,coef=c.tolist(),p=p,r=r,gyro=np.exp(a.x).tolist(),k=k,
           k_sd=np.std(slopes,ddof=1),b_sd=np.std(bias,ddof=1),train_count=len(V),gyro_count=len(gyro))
    d["v_sd"]=float(np.std([np.nanmedian(o["z"]-o["truth"])for o in train],ddof=1))
    for label,vs in [('visual',V),('inertial',np.asarray(gyro))]:
        d[label]={}
        for name,law0 in [('gauss',norm),('laplace',laplace),('student',student)]:
            d[label][name]=[float(x) for x in law0.fit(vs)]
    return d

def scales(o,c):
    G=np.hypot(c['gyro'][0],c['gyro'][1]*o['jitter'])
    S=np.linalg.norm(features(o)*np.array(c['coef']),axis=-1)
    return G,S
def metrics(q,s,p,r):
    return (1-p)*norm.cdf(q/s)+p*norm.cdf(q/(r*s))
def validate(c):
    summary=[];steps=[]
    for n in ROUTES[:4]:
        o=load_obs(n);g,s=scales(o,c)
        v=o['z']-o['truth'];e=o['old']+c['k']*o['omega']-o['truth']
        for target,x in [('visual',v),('inertial',e)]:
            valid=np.isfinite(x);z=x[valid]
            def record(label,lp,F):
                summary.append(dict(route=n,channel=target,model=label,n=len(z),nll=-lp.mean(),
                    p50=np.mean(abs(F-.5)<=.25),p68=np.mean(abs(F-.5)<=.34),p90=np.mean(abs(F-.5)<=.45),p95=np.mean(abs(F-.5)<=.475)))
            for name,m in [('gauss',norm),('laplace',laplace),('student',student)]:
                args=c[target][name]
                record(name,m.logpdf(z,*args),m.cdf(z,*args))
            if target=='visual':
                u=o['sigma'][valid]
                record('raw',norm.logpdf(z,scale=u),norm.cdf(z,scale=u))
                sig=np.hypot(c['share']*g[valid],s[valid]);r=np.hypot(c['share']*g[valid],s[valid]*c['r'])/sig
                y=z-c['mu']
                record('conditional',mixlog(y,sig,c['p'],r),metrics(y,sig,c['p'],r))
                for i in np.flatnonzero(valid):
                    steps.append(dict(route=n,idx=i,visual=x[i],gyro=e[i],sd=o['sigma'][i],g=g[i],s=s[i],gap=o['rev'][i],dist=o['repro'][i]))
            else:
                sd=g[valid]
                record('conditional',norm.logpdf(z,scale=sd),norm.cdf(z,scale=sd))
    save('calib_test.csv',summary);save('residuals.csv',steps)
    pooled=[]
    for key in dict.fromkeys((x['channel'],x['model']) for x in summary):
        a=[x for x in summary if (x['channel'],x['model'])==key]
        pooled.append(dict(channel=key[0],model=key[1],n=sum(x['n'] for x in a),**{k:np.average([x[k] for x in a],weights=[x['n']for x in a])for k in ('nll','p50','p68','p90','p95')}))
        print(key,np.round(list(pooled[-1].values())[3:],4))
    save('calib_summary.csv',pooled)
if __name__=='__main__':
    c=fit()
    with open('parameters.json','w')as f:json.dump(c,f,indent=2)
    print(c);validate(c)
