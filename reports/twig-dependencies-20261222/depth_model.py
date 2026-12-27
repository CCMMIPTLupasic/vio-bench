from base import *
from scipy.special import expit
from scipy.optimize import minimize
def data(n):
    z=np.load('depth/'+n+'.npz')
    d=dict(zip(z['keys'],z['data'].astype(float).T))
    return d
def features(center,spread,valid,back,photo):
    return np.column_stack([np.ones(len(center)),np.log(center),np.log1p(10*spread),1-valid,np.log1p(100*back),np.log1p(photo)])
def auc(y,v):
    a=y.sum();b=len(y)-a
    return (rankdata(v)[y].sum()-a*(a+1)*.5)/(a*b)if a*b else np.nan
def fit(x,y,w):
    def objective(p):
        z=np.einsum('ij,j->i',x,p)
        return np.sum(w*(np.logaddexp(0,z)-y*z)),np.einsum('i,ij->j',w*(expit(z)-y),x)
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method='BFGS',tol=1.e-7)
    assert np.linalg.norm(res.jac)<1.e-5
    return res.x
def stats(e):
    return dict(mean=e.mean(),median=np.median(e),p95=np.percentile(e,95),over20=np.mean(e>.2))
def main():
    fitdata={};metrics=[];coefs=[];evals=[];risk=[];bins=[]
    for n in cars:
        d=data(n);z=d['Z'];e=np.hypot(d['rx']-d['u'],d['ry']-d['v']);ok=np.isfinite(d['center'])
        for key in ('center','avg5','m2','m5','m10','m20','student','oracle'):
            val=d[key];err=np.abs(d['fb']/val/z-1);valid=np.isfinite(val)
            for tag,mask in [('paired',ok),('sync10',ok&(abs(d['dt'])<.01)),('miss',~ok),('small',ok&(e<=1)),('large',ok&(e>3)),('all',np.ones(len(z),bool))]:
                use=valid&mask
                if use.any():metrics.append(dict(route=n,model=key,part=tag,N=use.sum(),total=mask.sum(),**stats(err[use])))
        err=np.abs(d['fb']/d['center']/z-1)
        for tag,var in [('risk',d['risk']),('spread',d['spread5']),('proxy',e)]:
            for j,idx in enumerate(np.array_split(np.flatnonzero(ok)[np.argsort(var[ok])],5)):
                bins.append(dict(route=n,var=tag,q=j+1,N=len(idx),px=np.median(e[idx]),px3=(e[idx]>3).mean(),**stats(err[idx])))
        risk.append(dict(route=n,N=len(z),valid=ok.sum(),frames=len(np.unique(d['frame'])),pix50=np.median(e),pix95=np.percentile(e,95),rho=rho(e,d['risk']),rho_depth=rho(e[ok],err[ok]),spread_rho=rho(d['spread5'][ok],err[ok])))
        x=features(*(d[k][ok] for k in ('center','spread5','coverage5','back','photo')))
        fitdata[n]=x,err[ok]>.2
    for target in cars+['all']:
        train=[n for n in cars if n!=target]
        x=np.vstack([fitdata[k][0]for k in train]);y=np.concatenate([fitdata[k][1]for k in train])
        w=np.concatenate([np.full(len(fitdata[k][1]),1/len(fitdata[k][1]))for k in train])/len(train)
        for key,idx in [('center',[0,1]),('tracker',[0,1,4,5]),('patch',[0,1,2,3]),('both',list(range(6)))]:
            p=np.zeros(6);p[idx]=fit(x[:,idx],y,w)
            coefs.append(dict(route=target,model=key,**{'b'+str(j):v for j,v in enumerate(p)}))
            if target=='all':continue
            u,v=fitdata[target];q=expit(np.einsum('ij,j->i',u,p))
            evals.append(dict(route=target,model=key,N=len(q),auc=auc(v,q),brier=np.mean((v-q)**2),rate=v.mean(),pred=q.mean()))
    for f,r in [('depth_summary',metrics),('depth_coefs',coefs),('depth_scores',evals),('depth_risk',risk),('depth_bins',bins)]:save(f,r)
if __name__=='__main__':main()
