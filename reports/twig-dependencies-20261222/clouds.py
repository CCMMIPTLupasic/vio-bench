from base import *
def observations(n,k):
    src=k.split('_')[0]
    d=get(n,src);x=d[:,1];y=d[:,3];t=d[:,0]
    if k.endswith('_speed'):x=d[:,4]
    return t,x,y
def fields(n):
    if n in speeds:yield from ('v5','v10','v20','gap')
    if n in imu:
        for j in ('short','long'):
            yield j;yield j+'_speed'
            if n=='mh05':yield j+'bias';yield j+'bias_speed'
def mi(a,b,m):
    ix=a+b*m
    def ent(count):
        v=count[count>0]/len(a)
        return -np.sum(v*np.log2(v))
    return ent(np.bincount(a))+ent(np.bincount(b))-ent(np.bincount(ix))
def info(x,y,t,k,seconds,bins,repeat,rng):
    # full series including gaps; fixed time blocks; missing pairs filtered after permutation
    step=np.median(np.diff(t))
    size=round(seconds/step)
    chunks=[np.arange(i,min(len(t),i+size)) for i in range(0,len(t),size)]
    loc=np.isfinite(y)
    def disc(a):return np.searchsorted(np.quantile(a[np.isfinite(a)],np.arange(1,bins)/bins),a)
    a=disc(x);b=disc(y);b[~loc]=-1
    original=mi(a[loc],b[loc],bins)
    draws=[]
    for _ in range(repeat):
        idx=np.concatenate([chunks[j]for j in rng.permutation(len(chunks))])
        c=b[idx];valid=c>=0
        draws.append(mi(a[valid],c[valid],bins))
    draws=np.array(draws)
    return dict(bits=original,null=draws.mean(),excess=original-draws.mean(),p=(1+(draws>=original-1.e-10).sum())/(repeat+1))
def adjusted(rr):
    order=np.argsort(col(rr,'p'));s=1
    for j in range(len(order)-1,-1,-1):
        m=rr[order[j]]
        s=min(s,m['p']*len(order)/(j+1));m['q']=s
def bootstrap(x,y,t,rng):
    # percentiles after cluster resampling fixed 5 s temporal blocks
    blocks=[np.where((t//5)==z)[0]for z in np.unique(t//5)]
    values=[]
    for _ in range(399):
        idx=np.concatenate([blocks[i]for i in rng.integers(len(blocks),size=len(blocks))])
        values.append(rho(x[idx],y[idx]))
    return np.nanpercentile(values,[2.5,97.5])
def balanced(x,y,n=8):
    # treat each occupied equal-width bin alike; within a bin use all observations
    ix=np.clip(((x-x.min())/np.ptp(x)*n).astype(int),0,n-1)
    w=1/np.bincount(ix)[ix];w/=w.sum()
    a=x-np.sum(x*w);b=y-np.sum(y*w)
    return np.sum(a*b*w)/np.sqrt(np.sum(a*a*w)*np.sum(b*b*w))
def main():
    rows=[];sens=[];bins=[];rng=np.random.default_rng(20261222)
    for n in routes:
        for k in fields(n):
            t,x,y=observations(n,k)
            for view in ['signed','abs']:
                a,b=(x,y)if view=='signed'else(abs(x),abs(y))
                ok=np.isfinite(a+b);u,v=a[ok],b[ok]
                key=dict(route=n,kind=k,view=view)
                lo,hi=bootstrap(u,v,t[ok],rng)
                rows.append(dict(**key,N=len(u),pearson=corr(u,v),balanced=balanced(u,v),rho=rho(u,v),lo=lo,hi=hi,**info(a,b,t,k,5,4,999,rng)))
                for sec,nb in [(2,4),(10,4),(5,3),(5,6)]:
                    sens.append(dict(**key,seconds=sec,bins=nb,**info(a,b,t,k,sec,nb,249,rng)))
                for scheme in ('width','quantile'):
                    bounds=np.linspace(min(u),max(u),9) if scheme=='width' else np.quantile(u,np.linspace(0,1,9))
                    ids=np.searchsorted(bounds[1:-1],u)
                    for i in range(8):
                        mask=ids==i;z=v[mask]
                        if len(z):
                            bins.append(dict(**key,scheme=scheme,i=i,left=bounds[i],right=bounds[i+1],n=len(z),blocks=len(np.unique(t[ok][mask]//5)),x=np.mean(u[mask]),mean=z.mean(),median=np.median(z),p10=np.percentile(z,10),p90=np.percentile(z,90)))
        print(n,flush=True)
    adjusted(rows)
    save('clouds',rows);save('sensitivity',sens);save('bins',bins)
if __name__=='__main__':main()
