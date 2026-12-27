"""Parametric distribution check. No fitting on test observations."""
from distribution import *
from scipy import stats as ss
def fit():
    with np.load('pairs.npz')as z:a=dict(z)
    rows=[]
    for n in routes:
        mask=(a['route']==n)&(a['fb']<.5)
        # 10-frame overlapping windows. Training targets <= 32, test sources >= 51.
        # Last possible train input is 40, earliest possible test input is 43.
        train=mask&(a['t']<=32);test=mask&(a['s']>=51)
        assert np.max(a['t'][train])+8<np.min(a['s'][test])-8
        for field in ('co','lk','avg','dc','da','d'):
            x=a[field][train];y=a[field][test]
            positive=field=='d'
            choices=[ss.lognorm,ss.gamma,ss.weibull_min] if positive else [ss.norm,ss.laplace,ss.t]
            for family in choices:
                pars=family.fit(x,**({'floc':0} if positive else {}))
                d=family(*pars)
                thresh=d.ppf(.95) if positive else None
                if positive:coverage=np.mean(y<=thresh)
                else:coverage=np.mean((y>=d.ppf(.025))&(y<=d.ppf(.975)))
                nll=-np.mean(d.logpdf(y))
                rows.append(dict(route=n,field=field,model=family.name,train=len(x),test=len(y),
                    loc=pars[-2],scale=pars[-1],shape=pars[0] if len(pars)==3 else '',nll=nll,coverage95=coverage))
    save('fits',rows)
    for field in ('co','lk','avg','dc','da','d'):
        sub=[r for r in rows if r['field']==field]
        for model in sorted(set(r['model']for r in sub)):
            m=[r for r in sub if r['model']==model]
            print(field,model,round(np.mean([r['nll'] for r in m]),4),round(np.mean([r['coverage95'] for r in m]),3),sum(r['nll']==min(j['nll'] for j in sub if j['route']==r['route'])for r in m))
if __name__=='__main__':fit()
