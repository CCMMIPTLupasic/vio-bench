from base import *
from scipy.optimize import minimize_scalar,brentq
from scipy.special import gammaln,digamma
from scipy.stats import t as student,gamma,gennorm
laws=['gauss','laplace','student','cauchy','gamma','power','mix']
def normalize(y):
    # Common location and scale for shape comparison, from training samples only
    a,b,c=np.percentile(y,[25,50,75]);m=(a+2*b+c)/4
    return m,max(np.median(abs(y-m)),1.e-9)
def fit(x,w):
    r=np.abs(x);u=r*r;w=w/w.sum()
    avg=lambda a:np.sum(w*a)
    par={'gauss':[np.sqrt(avg(u))],'laplace':[avg(r)]}
    def tscale(nu):
        sc=brentq(lambda s:avg((nu+1)*u/(nu*s*s+u))-1,1e-8,1.e6)
        return sc
    def objective(nu):
        s=tscale(nu)
        return np.log(s)+.5*np.log(nu*np.pi)+gammaln(nu/2)-gammaln((nu+1)/2)+.5*(nu+1)*avg(np.log1p(u/(s*s*nu)))
    nu=minimize_scalar(objective,bounds=(.31,150),method='bounded').x
    par['student']=[tscale(nu),nu];par['cauchy']=[tscale(1.),1.]
    m=avg(r);z=np.log(m)-avg(np.log(np.maximum(1.e-10,r)))
    a=brentq(lambda a:np.log(a)-digamma(a)-z,.001,1.e5)
    par['gamma']=[m/a,a]
    def power(b):
        return np.log(b*avg(r**b))/b+gammaln(1/b)-np.log(b)+1/b
    b=minimize_scalar(power,bounds=(.2,6),method='bounded').x
    par['power']=[(b*avg(r**b))**(1/b),b]
    # Two centred Gaussian components with maximum likelihood via EM
    a=1.;b=4.;p=.8
    for _ in range(150):
        h=np.log(p/a)-u/(2*a*a);k=np.log((1-p)/b)-u/(2*b*b)
        q=np.exp(h-np.logaddexp(h,k));p=np.clip(avg(q),.001,.999)
        a=max(.01,np.sqrt(avg(q*u)/p));b=max(.01,np.sqrt(avg((1-q)*u)/(1-p)))
    par['mix']=[a,b,p]
    return par
def loss(key,p,x):
    s=p[0];z=abs(x)/s
    if key=='gauss':return np.log(s*np.sqrt(2*np.pi))+.5*z*z
    if key=='laplace':return np.log(2*s)+z
    if key=='gamma':return np.log(2*s)+gammaln(p[1])+z-(p[1]-1)*np.log(np.maximum(1.e-10,z))
    if key=='power':return np.log(2*s/p[1])+gammaln(1/p[1])+z**p[1]
    if key=='mix':
        a,b,w=p
        return -np.logaddexp(np.log(w)-loss('gauss',[a],x),np.log(1-w)-loss('gauss',[b],x))
    v=p[1];return np.log(s)+.5*np.log(v*np.pi)+gammaln(v/2)-gammaln((v+1)/2)+.5*(v+1)*np.log1p(z*z/v)
def quantify(key,p,r=.95):
    s=p[0]
    if key=='gauss':return 1.959963984540054*s
    if key=='laplace':return -np.log(1-r)*s
    if key=='gamma':return gamma.ppf(r,p[1])*s
    if key=='power':return gennorm.ppf((r+1)/2,p[1])*s
    if key=='mix':
        from scipy.special import erf
        a,b,w=p
        return brentq(lambda z:w*erf(z/(a*np.sqrt(2)))+(1-w)*erf(z/(b*np.sqrt(2)))-r,0,max(a,b)*12)
    return student.ppf((r+1)/2,p[1])*s
def family(n):
    if n in cars+spot:return 'm3ed'
    if n in ('summer','winter'):return 'fomo'
    return n
def profile(ps,x):
    # Refit a single width parameter on target training folds. Keep source shapes.
    ans={}
    for key,p in ps.items():
        def scaled(h):
            y=list(p);y[0]*=np.exp(h)
            if key=='mix':y[1]*=np.exp(h)
            return y
        res=minimize_scalar(lambda h:loss(key,scaled(h),x).mean(),bounds=(-12,12),method='bounded')
        ans[key]=scaled(res.x)
    return ans
def main():
    rows=[];params=[]
    for kind,ns in [('v10',speeds),('short',imu),('gap',other)]:
        ys={n:get(n,kind)[::10 if kind=='v10'else 1,3]for n in ns}
        ys={k:v[np.isfinite(v)]for k,v in ys.items()}
        zn={n:(y-normalize(y)[0])/normalize(y)[1]for n,y in ys.items()}
        for n,y in ys.items():
            for mode in ('within','route','dataset'):
                if mode=='dataset'and kind=='gap':continue
                if mode!='within':
                    keep=[s for s in ns if s!=n and (mode=='route' or family(s)!=family(n))]
                    pooled=np.concatenate([zn[s]for s in keep])
                    w=np.concatenate([np.full(len(zn[s]),1/len(zn[s]))for s in keep])
                    template=fit(pooled,w)
                errors={k:[]for k in laws};cover={k:[]for k in laws}
                for j,test in enumerate(np.array_split(np.arange(len(y)),5)):
                    train=np.delete(y,test);m,s=normalize(train)
                    if mode=='within':ps=fit((train-m)/s,np.ones(len(train)))
                    else:ps=profile(template,(train-m)/s)
                    val=(y[test]-m)/s
                    for key,p in ps.items():
                        errors[key].extend(loss(key,p,val)+np.log(s))
                        cover[key].extend((abs(val)<=quantify(key,p)).astype(float))
                        params.append(dict(kind=kind,route=n,mode=mode,fold=j,law=key,center=m,scale=s,p1=p[0],p2=p[1]if len(p)>1 else '',p3=p[2]if len(p)>2 else ''))
                scores={k:np.mean(v)for k,v in errors.items()}
                for key in laws:
                    rows.append(dict(kind=kind,route=n,mode=mode,law=key,N=len(y),nll=scores[key],delta=scores[key]-scores['laplace'],cover=np.mean(cover[key]),best=int(key==min(scores,key=scores.get))))
    save('tail_scores',rows);save('tail_params',params)
    agg=[]
    for kind in ('short','v10','gap'):
        for mode in ('within','route','dataset'):
            for key in laws:
                rr=[r for r in rows if r['kind']==kind and r['mode']==mode and r['law']==key]
                if not rr:continue
                delta=col(rr,'delta');cover=col(rr,'cover')
                agg.append(dict(kind=kind,mode=mode,law=key,routes=len(rr),wins=sum(col(rr,'best')),mean=delta.mean(),median=np.median(delta),better=(delta<-1.e-6).sum(),cover=cover.mean(),cal_error=np.mean(abs(cover-.95))))
    save('tail_summary',agg)
if __name__=='__main__':main()
