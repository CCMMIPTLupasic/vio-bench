"""Model the serial dependence of the visual innovation without a hard window."""
import math
import numpy as np
from scipy.optimize import minimize
from calibrate import scales,load_obs,CAL,json,save,ROUTES

def temporal(o,c,alpha,tau,training=False):
    # State: constant combined offset, gain correction, standardized colored residual.
    # alpha is the colored fraction of the narrow visual variance.
    g,s=scales(o,c)
    if training:
        e=c['k']*o['omega']-o['truth']
        y=o['z']-o['truth']-c['share']*(e-np.nanmedian(e))
        rate=np.zeros(len(y));g=np.zeros_like(g)
    else:
        y=o['z']-o['old']
        rate=o['omega']
    m=np.array([c['mu'],c['k'],0.])
    P=np.diag([c['v_sd']**2+(0 if training else c['b_sd']**2),0. if training else c['k_sd']**2,1.])
    rows=[]
    for i,dt in enumerate(o['dt']):
        rho=math.exp(-dt/tau)
        m[2]*=rho;P[2,:]*=rho;P[:,2]*=rho;P[2,2]+=1-rho*rho
        nll=p_broad=innovation=np.nan
        if np.isfinite(y[i]+rate[i]+s[i]+g[i]):
            h=np.array([1.,rate[i],math.sqrt(alpha)*s[i]])
            innovation=y[i]-h@m
            U=P@h
            var=h@U+(1-c['share'])**2*g[i]**2
            v=var+(1-alpha)*s[i]**2
            b=var+(c['r']**2-alpha)*s[i]**2
            ll0=math.log1p(-c['p'])-.5*(math.log(2*math.pi*v)+innovation**2/v)
            ll1=math.log(c['p'])-.5*(math.log(2*math.pi*b)+innovation**2/b)
            nll=-np.logaddexp(ll0,ll1)
            p_broad=math.exp(ll1+nll)
            pr=(1-p_broad)/v+p_broad/b
            m+=U*(pr*innovation)
            P+=np.outer(U,U)*(-pr+innovation**2*p_broad*(1-p_broad)*(1/v-1/b)**2)
        rows.append([*m,math.sqrt(P[1,1]),nll,p_broad,innovation])
    return np.array(rows)
def fit(c):
    sources=[load_obs(n) for n in CAL]
    def loss(x):
        return sum(np.nansum(temporal(o,c,x[0],np.exp(x[1]),training=True)[:,4])for o in sources)/c['train_count']
    opt=minimize(loss,[.5,0.],bounds=[(0.,.9999),(-5.,5.)],method='L-BFGS-B')
    print(opt.message,loss([0,0]),opt.fun,opt.x)
    assert opt.success
    return dict(alpha=opt.x[0],tau=np.exp(opt.x[1]))
if __name__=='__main__':
    c=json.load(open('parameters.json'))
    cfg=fit(c);print(cfg,flush=True)
    with open('memory.json','w')as f:json.dump(cfg,f,indent=2)
    rows=[]
    from probabilistic import estimate
    for n in ROUTES:
        o=load_obs(n)
        x=estimate(o,c)
        for tag,param in [('white',dict(alpha=0.,tau=1.)),('ar',cfg)]:
            v=temporal(o,c,**param)
            if tag=='white':
                ok=np.isfinite(x[:,3])
                np.testing.assert_allclose(x[ok,3],v[ok,1],atol=1.e-10)
                np.testing.assert_allclose(x[:,9],v[:,4],atol=1.e-8)
            e=v[:,6];mask=np.isfinite(e[1:]+e[:-1])
            rows.append(dict(route=n,model=tag,n=np.isfinite(e).sum(),nll=np.nanmean(v[:,4]),k=100*v[-1,1],sd=100*v[-1,3],corr=np.corrcoef(e[1:][mask],e[:-1][mask])[0,1]))
            print(n,tag,np.round(list(rows[-1].values())[3:],5))
    save('memory_scores.csv',rows)
