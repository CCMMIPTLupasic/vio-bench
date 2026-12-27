"""Causal estimators. None of these functions has access to ground truth."""
from playback import MotionScale,np
from types import SimpleNamespace
from scipy.special import erf

def smooth(x):
    return .25*(x[2:]+x[:-2])+.5*x[1:-1]

def legacy(t,v,f,mode='same'):
    # For centred smoothing, both signals refer to the central packet.
    # The result first becomes available at the end of the right-hand packet.
    out=np.zeros(len(t)); nodes=[]; m=MotionScale()
    if mode!='same':
        if mode=='smooth':
            v=smooth(v); f=smooth(f)
        elif mode=='delay':
            v=v[1:-1];f=f[1:-1]
        else: raise ValueError(mode)
        t=t[1:-1]
    for i,(ti,x,y) in enumerate(zip(t,v,f)):
        if not np.isfinite(y).all():nodes=[];m=MotionScale();continue
        nodes.append(SimpleNamespace(time=ti,velocity=x,force_mean=y))
        while nodes[0].time<ti-3.:nodes.pop(0)
        if len(nodes)>=3:out[i+(2 if mode!='same' else 0)]=m.update(nodes)
    return out

def fit(t,v,f,dt,density):
    # Regress mean integrated specific force on mean velocity, eliminating
    # a free offset and linear trend in each world axis.
    x=t-t.mean()
    V=v-v.mean(0)-x[:,None]*(x@v)/(x@x)
    den=(V*V).sum()
    if den<1.e-10:return 0.,np.inf
    h=V/den
    k=(h*(f-f.mean(0))).sum()-1.
    # For a white noise density q, each packet contributes the integral
    # of a linear interpolation of two adjacent reverse cumulative weights squared.
    l=h[::-1].cumsum(0)[::-1]; r=l-h
    var=density**2*np.sum(dt[:,None]*(l*l+l*r+r*r))/3.
    return k,var

def block(t,v,f,dt,density):
    k,var=fit(t,v,f,dt,density)
    chunks=np.array_split(np.arange(len(t)),6)
    K=[]
    for group in chunks:
        take=np.ones(len(t),bool);take[group]=False
        d,q=fit(t[take],v[take],f[take],dt[take],density)
        if not np.isfinite(q):return 0.,np.inf
        K.append(d)
    # Block jackknife scatter includes white noise as well. Avoid summing it twice.
    return k,max(var,5*np.var(K),1e-12)

def estimate(edges,v,f,times,acc):
    dt=np.diff(edges);t=edges[:-1]+dt*.5
    k=np.full(len(t),np.nan);std=k.copy(); q=k.copy(); white=k.copy()
    center=np.zeros(len(t));se=np.full(len(t),np.inf)
    start=0; last=0; sw=0.; sy=0.
    for i,ti in enumerate(t):
        if not np.isfinite(f[i]).all():
            start=i+1;sw=sy=0.;continue
        if edges[i+1]-edges[start]<6.-1.e-6 or i+1-start<12:continue
        sl=slice(start,i+1)
        a,b=times.searchsorted([edges[start],edges[i+1]])
        da=np.diff(acc[a:b],axis=0)
        # Proxy from high-frequency differences. Includes vibrations.
        q[i]=np.median(np.abs(da-np.median(da,axis=0)))/.67449*np.sqrt(.5*np.median(np.diff(times[a:b])))
        k[i],var=block(t[sl],v[sl],f[sl],dt[sl],q[i])
        white[i]=np.sqrt(fit(t[sl],v[sl],f[sl],dt[sl],q[i])[1])
        std[i]=np.sqrt(var)
        decay=np.exp(-(edges[i+1]-edges[start])/45.)
        sw=sw*decay+1/var;sy=sy*decay+k[i]/var
        start=i+1
        if sw>0: center[i]=sy/sw;se[i]=sw**-.5
        last=i
        continue
    idx=np.maximum.accumulate(np.where(np.isfinite(k),np.arange(len(t)),0))
    return dict(local=k,sd=std,density=q,white=white,mu=center[idx],se=se[idx])

def gates(c,stamps,acc):
    edges=c['poses'][::2,0]; f=c['f']
    t=edges[:-1]+.5*np.diff(edges)
    v=np.diff(c['poses'][::2,1:4],axis=0)/np.diff(edges)[:,None]
    d=estimate(edges,v,f,stamps,acc)
    for mode in ('same','delay','smooth'):d[mode]=legacy(t,v,f,mode)
    np.testing.assert_allclose(d['same'],c['b'],atol=1.e-10)
    return d

def policy(d,mode):
    if mode in ('same','delay','smooth','sign','magnitude'):
        b=d.get(mode,d['same'])
        if mode=='sign':return lambda j,s:s if b[j]*s>0 else 0.
        if mode=='magnitude':return lambda j,s:np.sign(s)*min(abs(s),abs(b[j])) if b[j]*s>0 else 0.
        w=b**4/(b**4+.005**4)
        return lambda j,s:s*w[j] if b[j]*s>0 else 0.
    b=d['mu'];se=d['se']
    if mode=='prob':
        u=erf(b/(np.sqrt(2.)*se))
        return lambda j,s:s*abs(u[j]) if u[j]*s>0 else 0.
    if mode=='odds':
        return lambda j,s:s*max(0.,np.tanh((2*b[j]*s-s*s)/(4.*se[j]**2)))
    if mode=='stereo':return lambda j,s:s
    raise ValueError(mode)
