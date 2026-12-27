"""Model relative increments as stationary pose error differences plus drift."""
from gravity import *
def residual(w,src='gyro'):
    b=w.b;t=b[:,0];B=R.from_quat(b[:,4:]);u=axes(w.ref,b)['comp']
    raw=w.raw;good=np.isfinite(raw).all(1)&(np.diff(t)<1)
    if src=='klt':
        h=np.load(OLD/f'result/{w.n}-compare.npz')['softpoint']
        raw=np.where(np.isfinite(h).all(1)[:,None],h,raw)
    q=B[:-1]*R.from_rotvec(np.nan_to_num(raw))*B[1:].inv()
    y=angle(q,u[:-1])
    y[~good]=np.nan
    return y,u
def moments(x):
    v=x-np.nanmean(x)
    a=np.nanmean(v*v);b=np.nanmean(v[1:]*v[:-1])
    return np.rad2deg(np.sqrt(a)),b/a,np.nanmean(v[2:]*v[:-2])/a
def adjust(y,dt):
    # y = x(t) - x(t-1) + v(t); independent instantaneous x with var R, v with var Q dt.
    # Online method of moments. No prior route calibration.
    sx=ss=lag=tm=N=nl=0.;last=None;mean=0.;P=None;out=[];weights=[]
    for z,h in zip(y,dt):
        if not np.isfinite(z):
            last=None;mean=0.;P=None;out.append(0.);weights.append(0.);continue
        # The variance estimates use strictly previous increments.
        if nl>0 and ss>0:
            V=ss/N;R0=np.clip(-lag/nl,0.,V/2);Q=max(V-2*R0,0.)*N/tm
            if P is None:P=R0
            k=R0/max(R0+P+h*Q,1.e-20)
            mean=k*(mean+z);P=R0*(1.-k)
        else:k=0.;mean=0.
        out.append(mean);weights.append(k)
        if last is not None:lag+=last*z;nl+=1
        N+=1;ss+=z*z;tm+=h;last=z
    return np.array(out),np.array(weights)
def estimate(w,source,mode):
    y,u=residual(w,source);v,g=adjust(y,np.diff(w.b[:,0]))
    r=np.r_[0.,v]
    q=R.from_rotvec(r[:,None]*u)
    if mode=='post':return q
    return rotate(w.b,q)
def one(n):
    w=Replay(n);w.evaluate('base');rows=[]
    for m in ['gyro','klt']:
        x,u=residual(w,m);sd,c1,c2=moments(x)
        v,k=adjust(x,np.diff(w.b[:,0]))
        rows.append(dict(route=n,source=m,sd=sd,lag=c1,lag2=c2,weight=np.mean(k),max_deg=np.rad2deg(max(abs(v)))))
        w.evaluate(m,estimate(w,m,'pre'))
        q=estimate(w,m,'post')
        idx=np.maximum(w.b[:,0].searchsorted(w.a['at'],side='right')-1,0)
        w.evaluate(m+'_post',paths={s:rotate(p,q[idx])for s,p in w.paths['base'].items()})
    save('trace/'+n+'-lag.csv',w.results);return rows,w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:
        a,b=zip(*pool.map(one,ALL))
        save('lag_stats.csv',sum(a,[]));save('lag.csv',sum(b,[]))
