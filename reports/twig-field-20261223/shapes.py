from distribution import *
from scipy.optimize import minimize
from scipy.special import gammaln
def loss(x,df,s):
    return np.log(s)+.5*np.log(df*np.pi)+gammaln(df/2)-gammaln((df+1)/2)+.5*(df+1)*np.log1p((x/s)**2/df)
def candidate(train,test):
    mu=train.mean();sigma=train.std();loc=np.median(train);b=abs(train-loc).mean()
    normal=.5*np.log(2*np.pi)+np.log(sigma)+.5*((test-mu)/sigma)**2
    lap=np.log(2*b)+abs(test-loc)/b
    def cost(p):return loss(train-p[0],np.exp(p[1]),np.exp(p[2])).mean()
    res=minimize(cost,[loc,np.log(3),np.log(np.median(abs(train-loc)))],method='L-BFGS-B',bounds=[(None,None),(-3,8),(-9,9)])
    assert res.success
    center,v,s=res.x
    student=loss(test-center,np.exp(v),np.exp(s))
    return dict(normal=normal.mean(),laplace=lap.mean(),student=student.mean(),df=np.exp(v),scale=np.exp(s),center=center,sigma=sigma)
def run(group):
    d=load_cases(group);raw=d['raw'];rows=[];cc=[]
    x=d['pred60'];fit=np.isfinite(x);age=d['age']
    routes=np.array([cases()[j][1] for j in range(len(cases()))])[d['clip']]
    # compare the same central observations. Genuine temporal hold-out is not claimed.
    sets={'track':raw,'predicted':x,'difference':raw-x}
    for lo,hi in [(1,2),(3,5),(6,9)]:
        valid=fit&(age>=lo)&(age<=hi)
        for route in np.unique(routes):
            train=valid&(routes!=route);test=valid&(routes==route)
            for key,metric in sets.items():
                rows.append(dict(group=group,held=route,age=str(lo)+'-'+str(hi),metric=key,n=test.sum(),**candidate(metric[train],metric[test])))
        for field in ['mad60','med60']:
            value=abs(d[field]);ok=valid&np.isfinite(value)
            q=np.quantile(value[ok],[.25,.5,.75])
            for k in range(4):
                sel=ok&(np.searchsorted(q,value)==k)
                v=abs(raw[sel])
                cc.append(dict(group=group,age=str(lo)+'-'+str(hi),stat=field,quartile=k+1,N=len(v),median_stat=np.median(value[sel]),median_error=np.median(v),p95=np.percentile(v,95),over2=np.mean(v>2)))
    return rows,cc
if __name__=='__main__':
    data=[run(group)for group in ('car','spot')]
    save('families',sum([x for x,y in data],[]));save('windows',sum([y for x,y in data],[]))
