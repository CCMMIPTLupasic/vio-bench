"""Pairwise Student likelihood for correlated signed epipolar deviations.

Fit margins and dependence on an earlier time slice. Each observation chooses
at most one neighbor in its own frame pair. Intervals cluster by target time.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import gammaln
from labels import d,groups,write,ci

def margin(a,y,train):
    # Positive marginal scale in px, with a robust Student loss.
    x=np.c_[np.ones(len(a)),np.log(a[:,1]-a[:,0]),np.log1p(100*(1-a[:,7])),
            np.log1p(np.linalg.norm(a[:,5:7]-a[:,3:5],axis=1))]
    X=x[train];y0=y[train]
    def objective(b):
        l=np.einsum('ij,j->i',X,b)
        scaled=y0*y0*np.exp(-2*l)
        cost=(l+2.5*np.log1p(scaled/4.)).mean()
        return cost,np.einsum('ij,i->j',X,1.-5.*scaled/(4.+scaled))/len(l)
    r=minimize(objective,np.zeros(4),method='L-BFGS-B',jac=True)
    assert r.success
    return np.exp(np.einsum('ij,j->i',x,r.x)),r.x

def density(z,w,rho):
    # bivariate t4 after standardizing by the two univariate scales
    D=1.-rho**2
    return -np.log(2*np.pi)-.5*np.log(D)-3*np.log1p((z**2+w**2-2*rho*z*w)/(4*D))
def student(z):
    return gammaln(2.5)-gammaln(2)-.5*np.log(4*np.pi)-2.5*np.log1p(z**2/4)
def pairs(a,e,n,time,limit=80):
    result=[];rng=np.random.default_rng(16)
    for ids in groups(a):
        if len(ids)<3:continue
        x=a[ids,3:5];D=cdist(x,x);np.fill_diagonal(D,np.inf)
        j=D.argmin(1);m=D.min(1)
        i=np.flatnonzero(m<=limit)
        # Keep each unordered pair at most once.
        pick=i[(j[j[i]]!=i)|(i<j[i])]
        perm=rng.permutation(len(ids))
        k=ids[pick];l=ids[j[pick]]
        projected=np.einsum('ij,ij->i',n[k],n[l])
        shuffle=D[perm[pick],perm[j[pick]]]
        result.append(np.c_[e[k],e[l],m[pick],projected,shuffle,time[k],a[k,1]])
    return np.concatenate(result).T
def run():
    with np.load(d/'labelled.npz') as data:
        a,e,n,t=data['rows'].astype(float),data['signed'],data['normal'],data['time']
    scale,b=margin(a,e,a[:,1]<=500)
    z,w,r,angle,shuffled,clock,frame=pairs(a,e/scale,n,t)
    train=frame<=500;test=frame>=600
    def objective(p):
        b,l=p
        return -density(z[train],w[train],b*angle[train]*np.exp(-.5*(r[train]/l)**2)).mean()
    res=minimize(objective,[.6,40.],method='L-BFGS-B',bounds=[(0,.99),(3.,180.)],options={'gtol':1.e-9,'ftol':1.e-12})
    assert res.success
    amp,length=res.x
    print('margin',b,'correlation',res.x)
    pred=lambda rad:density(z,w,amp*angle*np.exp(-.5*(rad/length)**2))
    base=density(z,w,0.)
    separate=student(z)+student(w)
    joint=pred(r)
    fake=pred(shuffled)
    rows=[]
    for lo,hi in [(0,20),(20,40),(40,80),(0,80)]:
        pick=test&(r>=lo)&(r<hi)
        ts=clock[pick]
        if not len(ts):continue
        aligned=z[pick]*w[pick]*angle[pick]
        row=dict(min_distance=lo,max_distance=hi,n=len(ts),amp=amp,length=length,agreement=np.mean(aligned>0))
        for mode,ref in [('diagonal',base),('permuted',fake),('separate',separate)]:
            delta=(joint-ref)[pick]
            low,high=ci(ts,delta)
            row.update({mode:delta.mean(),mode+'_low':low,mode+'_high':high})
        rows.append(row)
        print(lo,hi,len(ts),np.round([row[k] for k in ('agreement','diagonal','diagonal_low','diagonal_high','permuted','separate')],4))
    write('likelihood.csv',rows)
if __name__=='__main__':run()
