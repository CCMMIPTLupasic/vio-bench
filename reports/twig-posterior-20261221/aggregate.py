from summary import *
MODELS=['previous','dynamic_mean','dynamic_full','auto','wide']
def group(rows,n,m,key):
    return np.array([float(r[key]) for r in rows if r['route']==n and r['model']==m])
def aggregate():
    results=matrix()
    seeds=read('seeds')+read('rates')
    cold=read('restart')+read('rate_restart')
    rows=[]
    for n in ROUTES:
        baseline=results[n,'strict']
        prior=group(seeds,n,'previous','ape')
        for m in MODELS:
            avg=lambda k:group(seeds,n,m,k).mean()
            a=group(seeds,n,m,'ape')
            b=group(cold,n,m,'pct')[1:]
            assert len(a)==8 and len(b)==3
            rows.append(dict(route=n,model=m,base=baseline['ape'],previous=prior.mean(),ape=avg('ape'),
                           pct=avg('pct'),incremental_pct=100*(avg('ape')/prior.mean()-1),wins=sum(a<float(baseline['ape'])),wins_vs_previous=sum(a<prior),min_ape=a.min(),max_ape=a.max(),base95=baseline['p95'],p95=avg('p95'),bias10=avg('bias10'),restart_wins=sum(b<0),worst=b.max()))
    save('comparison.csv',rows)
if __name__=='__main__':
    aggregate()
    d=matrix('comparison')
    for m in MODELS:
        print(m,np.round([col(d,m,k).mean() for k in ('pct','incremental_pct')],4),
              [col(d,m,k).sum() for k in ('wins','wins_vs_previous','restart_wins')],col(d,m,'worst').max(),col(d,m,'ape').round(4),col(d,m,'p95').round(4))
