from base import *
from tails import *
from clouds import bootstrap,balanced
from scipy.special import gammaln
from scipy.optimize import minimize
def pixels():
    d=[r for r in read('middle')if r['accepted']=='1'];e=col(d,'epe')
    scene=np.array([r['scene']for r in d]);out=[]
    for n in np.unique(scene):
        u=e[scene!=n];v=e[scene==n]
        # q(r) is a density of a radius. Divide it by 2 pi r to obtain a 2D density.
        a,_,s=gamma.fit(u,floc=0)
        gamma_loss=np.mean(-gamma.logpdf(v,a,scale=s)+np.log(2*np.pi*v))
        def neg(p,w):
            k,t=np.exp(p)
            return np.log(2*np.pi)+2*np.log(t)-np.log(k)+gammaln(2/k)+(w/t)**k
        par=minimize(lambda p:neg(p,u).mean(),[-.6,-2.],bounds=[(-3,1),(-16,3)]).x
        cauchy=lambda log,w:np.log(2*np.pi)+2*log+1.5*np.log1p(w**2*np.exp(-2*log))
        cc=minimize_scalar(lambda log:cauchy(log,u).mean(),bounds=(-10,5),method='bounded').x
        old=next(r for r in read('laws')if r['scene']==n)
        cond=next(r for r in read('conditional')if r['scene']==n and r['model']=='both')
        out.append(dict(scene=n,gauss=old['normal'],laplace=old['laplace'],student=old['student'],mix=old['mix'],gamma=gamma_loss,power=neg(par,v).mean(),cauchy=cauchy(cc,v).mean(),conditional=cond['nll'],gamma_shape=a))
    save('pixel_tail',out)
def sub():
    out=[];rng=np.random.default_rng(42)
    for n in speeds:
        d=get(n,'v10');t,x,v,y=d.T
        for key,m in [('all',x>=0),('moving',x>.3),('nonoverlap',np.arange(len(t))%10==0),('moving_independent',(np.arange(len(t))%10==0)&(x>.3)),('first',t<np.median(t)),('last',t>=np.median(t))]+([('slow',x<7),('mid',(x>=7)&(x<8)),('fast',x>=8),('fastest',x>=8.5)]if n=='m3ed'else []):
            z=y[m];a=x[m];b=abs(z)
            l,h=bootstrap(a,b,t[m],rng)
            out.append(dict(route=n,group=key,n=len(a),signed=rho(a,z),absolute=rho(a,b),lo=l,hi=h,balanced=balanced(a,b),bias=z.mean(),mae=b.mean(),p95=np.percentile(b,95)))
    save('motion',out)
def causal():
    out=[]
    for n in speeds:
        d=get(n,'v10')[::10];y=d[1:,3]
        # Temporal folds and 1 s purge, same test set for every model
        for cov,x in [('constant',np.zeros(len(y))),('prev_est',d[:-1,2]),('prev_ref',d[:-1,1]),('ref',d[1:,1])]:
            losses=[];covers=[];slope=[];qq=[]
            for idx in np.array_split(np.arange(len(y)),5):
                train=np.abs(np.arange(len(y))[:,None]-idx).min(1)>1
                center=np.median(y[train]);u=abs(y-center)
                feat=np.log1p(x)
                def loss(par):
                    log=par[0]+par[1]*feat
                    return np.log(2)+log+u*np.exp(-log)
                res=minimize(lambda p:loss(p)[train].mean(),[np.log(u[train].mean()),0.],bounds=[(-15,10),(-5,5)])
                assert res.success
                sp=np.exp(res.x[0]+res.x[1]*feat[idx])
                losses.extend(loss(res.x)[idx]);covers.extend((u[idx]<=-np.log(.05)*sp).astype(float))
                slope.append(res.x[1]);qq.extend(sp)
            out.append(dict(route=n,model=cov,N=len(y),nll=np.mean(losses),cover=np.mean(covers),slope=np.mean(slope),sharpness=np.mean(qq)))
        for r in out[-4:]:r['delta']=r['nll']-out[-4]['nll']
    save('causal',out)
if __name__=='__main__':pixels();sub();causal()
