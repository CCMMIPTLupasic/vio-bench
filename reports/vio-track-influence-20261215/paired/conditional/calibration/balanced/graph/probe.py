from gravity import data,DS,prep,rotation,apply,emit,position,metric,Rotation
from replay_cpu import evaluate
import numpy as np
from pathlib import Path
import csv
root=Path(__file__).parent
def inputs(n):
    a=data(n)
    with np.load(n+'.npz') as z:
        a.update({k:z[k] for k in ('raw','profile','covered','course','gyro')})
    return a
def norm(y):return np.linalg.norm(y,axis=1)
def publish(a,x):
    rot=rotation(a,x,prep(a,x),start=15.,exact=False)
    y=apply(x,rot)
    p=emit(a,y)
    original=a['native'][::2]
    updated=y[::2]
    t=original[:,0]
    u,v=norm(np.diff(original[:,1:4],axis=0)),norm(np.diff(updated[:,1:4],axis=0))
    w=np.minimum(1.,.12/np.maximum(np.abs(v/np.maximum(u,1.e-8)-1.),1.e-6))
    w[u<1.e-6]=0.
    idx=np.maximum(0,t.searchsorted(t-1.,side='right')-1)
    if np.any(np.diff(t)>1.):
        idx=np.maximum(idx,np.maximum.accumulate(np.r_[0,np.where(np.diff(t)>1.,np.arange(1,len(t)),0)]))
    def path(d):
        g=np.r_[0.,np.cumsum(w*d)]
        return g-g[idx]+.5
    travel=norm(original[:,1:4]-original[idx,1:4])
    r=1+(path(v)/path(u)-1)*travel**4/(1+travel**4)
    mask=np.isfinite(a['at']);k=t.searchsorted(a['at'][mask])
    anchor=updated[k,1:4]
    p[mask,1:4]=anchor+r[k,None]*(p[mask,1:4]-anchor)
    return p,y
def evaluate_run(a,x):
    p,y=publish(a,x)
    t,u,v=position(a,p);e=u-v
    q=dict(ape=metric(a,p),settled=metric(a,y),end=np.linalg.norm(e[-1]-e[0]))
    for interval in (2,10,30):
        idx=t.searchsorted(t+interval);s=np.flatnonzero(idx<len(t));s=s[(t[idx[s]]-t[s])<(interval+.3)]
        v0=v[idx[s]]-v[s];u0=u[idx[s]]-u[s]
        diff=u0-v0
        q['step'+str(interval)]=np.mean(abs(norm(u0)-norm(v0)))
        q['vector'+str(interval)]=norm(diff).mean()
        good=norm(v0)>.5
        long=np.sum(diff[good]*v0[good],axis=1)/norm(v0[good])
        lat=norm(np.cross(diff[good],v0[good]))/norm(v0[good])
        q['along'+str(interval)]=np.sqrt(np.mean(long**2))
        q['across'+str(interval)]=np.sqrt(np.mean(lat**2))
    return q
def revise(x,scale):
    y=x.copy(); u=np.diff(x[:,1:4],axis=0)
    y[1:,1:4]=x[0,1:4]+np.cumsum(u*np.repeat(scale,2)[:len(u),None],axis=0)
    return y
def probe(a):
    x=a['raw']; h=a['profile']; g=h[:,2]; c=h[:,3]
    length=norm(x[2::2,1:4]-x[:len(h)*2:2,1:4])
    print(a['ds'],'missing',round(length[c<10].sum(),2),'of',round(length.sum(),2),'APE, terminal, along10, across10',flush=True)
    yield 'current',x
    for span in (1,5,20):
        past=np.ones(len(g))
        t=x[2::2,0]
        for j in np.flatnonzero(c<10):
            start=t.searchsorted(t[j]-span)
            hist=g[start:j][c[start:j]>=10]
            if len(hist):past[j]=np.median(hist)
        yield 'fallback'+str(span),revise(x,np.r_[past,1.])
if __name__=='__main__':
    rows=[]
    for n in DS:
        a=inputs(n)
        p,y=publish(a,a['raw'])
        np.testing.assert_allclose(p[:,:4],np.load(n+'-sim.npz')['candidate'][:,:4],rtol=0.,atol=1.e-6)
        for tag,x in probe(a):
            r=evaluate_run(a,x)
            rows.append(dict(ds=n,variant=tag,**r))
            print(tag,*[round(r[f],4) for f in ('ape','end','along10','across10')],flush=True)
    with (root/'probe.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
