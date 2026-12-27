"""Look for a shared scale shift using the pre-existing metric graph as a check.
This only detects disagreement between the two branches. Shared depth changes
upstream of both branches cannot be diagnosed using this statistic.
"""
from common_error import *
def quantities(a):
    t=a['pre'][2::2,0]
    x=a['log'][:,1]
    l=norm(np.diff(a['native'][:len(a['pre']):2,1:4],axis=0))
    sigma=np.sqrt(a['cov'][:,9,9])/np.maximum(.3,x)
    ok=np.isfinite(sigma)&(l>.05)
    y=norm(np.diff(a['pre'][::2,1:4],axis=0))
    est=np.clip(np.log(np.maximum(1.e-5,y)/np.maximum(.001,l)),-.25,.25)
    return t,ok,est,np.where(ok,sigma,.1),np.clip(np.log(np.maximum(x,1.e-5)),-.25,.25)
def contrast(t,ok,z,short,long,threshold=0.,policy='soft'):
    c=np.vstack([np.zeros((1,3)),np.cumsum(np.c_[ok,z*ok,z*z*ok],axis=0)])
    mid=t.searchsorted(t-short);left=t.searchsorted(t-short-long)
    def interval(x):
        n=x[:,0]
        avg=x[:,1]/np.maximum(1.,n)
        var=np.maximum(.0001,x[:,2]/np.maximum(n,1.)-avg*avg)
        return avg,var,n
    u,v,m=interval(c[1:]-c[mid]);x,w,n=interval(c[mid]-c[left])
    d=u-x
    support=ok&(m>=np.maximum(1,(np.arange(len(t))-mid+1)*.5))&(n>=12)
    if policy=='soft':
        weight=1./(1.+(threshold/np.maximum(abs(d),1.e-6))**4)
    elif policy=='test':
        sd=np.sqrt(w/np.maximum(1,n)+v/np.maximum(1,m))
        weight=np.maximum(0.,1.-(threshold*sd/np.maximum(abs(d),1.e-6))**2)
    elif policy=='isolate':
        # Downweight events where the disagreement is due to isolated bad observations.
        weight=np.maximum(0.,1.-(threshold**2+v/np.maximum(m,1.))/np.maximum(d*d,1.e-10))
    else:raise KeyError(policy)
    return np.clip(d,-.05,.05)*weight*support
def configurations():
    for source in ('packet','graph'):
        for short in (.1,.6,1.5,3.):
            for long in (5.,15.,40.):
                for threshold,policy in [(0.,'soft'),(.015,'soft'),(.025,'soft'),(1.5,'test'),(2.5,'test'),(.012,'isolate')]:
                    yield f'{source}-{short:g}-{long:g}-{policy}-{threshold:g}',dict(source=source,short=short,long=long,threshold=threshold,policy=policy)
def response(q,source,**cfg):
    t,ok,v,sig,x=q
    return contrast(t,ok,x if source=='packet' else v,**cfg)
def adjust(y,d,amount=1.):
    return scaled(y,np.exp(-amount*np.repeat(d,2)))
def pilot():
    rows=[];stats=[]
    for v in ['main','wide']:
        for n in routes:
            a=load(n,v);q=quantities(a)
            y=np.load(root/'frozen'/f'{n}-{v}-joint.npz')['y']
            rows.append(evaluate(a,y,'joint'))
            for tag,cfg in configurations():
                d=response(q,**cfg)
                stats.append(dict(ds=n,variant=v,model=tag,active=np.mean(abs(d)>.005),mean=d.mean(),std=d.std()))
                for r in (.25,1.):rows.append(evaluate(a,adjust(y,d,r),tag+f'-{r:g}'))
            print(n,v,flush=True)
            write('scale-check.csv',rows);write('scale-activation.csv',stats)
if __name__=='__main__':pilot()
