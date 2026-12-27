import numpy as np
from scipy.special import logsumexp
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
