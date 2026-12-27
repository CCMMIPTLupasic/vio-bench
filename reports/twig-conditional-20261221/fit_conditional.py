"""Cross-route log-scale regression, equal mass per training recording."""
from pathlib import Path
import numpy as np,csv,math
from scipy.optimize import minimize
from scipy.stats import spearmanr
from scipy.special import gammaln
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
routes=['m3ed','ponds','sand','city','summer','winter','rosario']
family=dict(zip(routes,['m3ed']*4+['fomo']*2+['rosario']))
tasks=['rotation','velocity','innovation','KLT','gyro_hf','acc_hf']
parts={'flat':[],'motion':[0,1,2],'vibration':[3,4],'scene':[5,6,7],'all':list(range(8))}
features=['speed','turn','accel','acc_hf','gyro_hf','distance','spread','count']
def save(name,rows):
    with open(P/name,'w') as f:
        wr=csv.DictWriter(f,rows[0]);wr.writeheader();wr.writerows(rows)
def read(name):
    with open(P/name) as f:return list(csv.DictReader(f))
def dataset(n):return dict(np.load(P/'data'/f'{n}.npz'))
def transform(d):
    return np.log1p(d['raw']/[.5,.05,.1,.1,.005,1.,.5,50])
def loss(y,ls,kind):
    v=y*np.exp(-ls)
    if kind=='N':return ls+.5*v*v+.5*np.log(2*np.pi),1-v*v
    if kind=='L':return ls+abs(v)+np.log(2),1-abs(v)
    return ls+2.5*np.log1p(v*v/4)+np.log(8./3.),1-5*v*v/(4+v*v)
def fit(X,y,weights,kind,reg=.02):
    # Avoid huge training arrays in BLAS. Inputs already reduced to signed scalars.
    D=X.shape[1];m=np.sum(weights[:,None]*X,0);s=np.sqrt(np.sum(weights[:,None]*(X-m)**2,0))
    s=np.maximum(s,.05)
    A=np.clip((X-m)/s,-4,4)
    def obj(p):
        z=p[0]+np.einsum('ij,j->i',A,p[1:])
        c,g=loss(y,z,kind);g*=weights
        return float(np.sum(c*weights)+.5*reg*np.sum(p[1:]**2)),np.r_[g.sum(),np.einsum('i,ij->j',g,A)+reg*p[1:]]
    p0=np.r_[np.log(max(1.e-8,np.sum(abs(y)*weights))),np.zeros(D)]
    r=minimize(obj,p0,jac=True,method='L-BFGS-B',bounds=[(-20,10)]+[(-2,2)]*D)
    assert r.success or np.linalg.norm(r.jac)<1.e-3,r.message
    return (m,s,r.x)
def predict(theta,x):
    m,s,p=theta
    return p[0]+np.einsum('ij,j->i',np.clip((x-m)/s,-4,4),p[1:])
def series(d,target,thin=False):
    ind=d[target+'_idx'];x=transform(d)[ind];y=d[target]
    if thin and len(y)>6000:
        k=np.random.default_rng(42).choice(len(y),6000,replace=False)
        x=x[k];y=y[k]
    return np.repeat(x,y.shape[1],axis=0),y.ravel()
def training(datasets,ns,target):
    data=[series(datasets[n],target,True) for n in ns]
    return np.vstack([v[0] for v in data]),np.concatenate([v[1] for v in data]),np.concatenate([np.full(len(y),1/(len(y)*len(ns))) for x,y in data])
def run(target):
    ds={n:dataset(n) for n in routes}
    output=[];coeff=[];preds={};examples=[]
    for n in routes:
        d=ds[n];Z=transform(d);Y=d[target]
        for hold in ('route','family'):
            train=[r for r in routes if (r!=n if hold=='route' else family[r]!=family[n])]
            assert n not in train
            X,y,w=training(ds,train,target)
            for tag,cols in parts.items():
                if hold=='family' and tag not in ('flat','all'):continue
                for kind in (('T','N','L') if tag in ('flat','all') else ('T',)):
                    theta=fit(X[:,cols],y,w,kind)
                    ls=predict(theta,Z[:,cols]); ix=d[target+'_idx'];l=ls[ix,None]
                    nll=loss(Y,l,kind)[0];r=abs(Y)/np.exp(l)
                    mad=np.median(r)
                    obs=np.linalg.norm(Y,axis=1)
                    rho=float(spearmanr(ls[ix],obs).statistic) if cols else 0
                    output.append(dict(route=n,task=target,hold=hold,features=tag,model=kind,n=len(Y),nll=nll.mean(),median=mad,tail=np.percentile(r,99)/mad,rank=rho))
                    if tag=='all' and kind=='T':
                        coeff.append(dict(route=n,task=target,hold=hold,training=' '.join(train),intercept=theta[2][0],**dict(zip(features,theta[2][1:]))))
                    if kind=='T' or target in ('velocity','rotation','innovation'):
                        preds[f'{hold}_{n}_{kind}_{tag}']=ls
    save(target+'-cv.csv',output);save(target+'-coef.csv',coeff)
    if preds:np.savez_compressed(P/(target+'-pred.npz'),**preds)
    print(target,'done',flush=True)
    return output,coeff
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:out=list(pool.map(run,tasks))
    save('cv.csv',sum((v[0] for v in out),[]));save('coefficients.csv',sum((v[1] for v in out),[]))
