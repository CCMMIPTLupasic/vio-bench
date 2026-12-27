"""Estimate packet noise and propagate near-white component to the local IMU constraints."""
from reweight import *
from fit_conditional import save as savecsv
def highpass(t,x):
    i=np.arange(1,len(t)-1,3)
    alpha=((t[i]-t[i-1])/(t[i+1]-t[i-1]))[:,None]
    return (x[i]-(1-alpha)*x[i-1]-alpha*x[i+1])/np.sqrt(1+(1-alpha)**2+alpha**2)
def compare(a,b):
    # Same train set and test set. Held out triples never supply the local scale.
    mu=a.mean(0);med=np.median(a,axis=0);sd=np.maximum(1e-10,a.std(0));u=np.maximum(1e-10,np.mean(abs(a-med),axis=0))
    return np.log(np.sqrt(2*np.pi)*sd)+.5*((b-mu)/sd)**2-np.log(2*u)-abs(b-med)/u
def local(n,d,a):
    o=dict(np.load(OLD/f'signals/{n}-obs.npz'));edge=d['edges'];N=len(edge)-1
    ratios=[];rows=[]
    for src,tt,x in [('acc_hf',a['stamps'],a['acc']),('gyro_hf',o['stamps'],o['rates'])]:
        scales=[];loss=[];prev=[];last=None;rolling=[];recent=[];past=[]
        for packet,(l,r) in enumerate(zip(edge,edge[1:])):
            lo,hi=tt.searchsorted([l,r]);z=highpass(tt[lo:hi],x[lo:hi])
            if not np.isfinite(d["f"][packet]).all():
                scales.append(0.);last=None;continue
            assert len(z)>=7
            train=z[::2];check=z[1::2]
            # One trailing second, excluding held-out triples of the current packet.
            recent=[(ts,vals) for ts,vals in recent if ts>r-1.]
            if recent:past.extend(compare(np.vstack([v for _,v in recent]),check))
            rolling.extend(compare(np.vstack([v for _,v in recent]+[train]),check))
            recent.append((r,z))
            loss.extend(compare(train,check))
            if last is not None:prev.extend(compare(last,check))
            last=z
            scales.append(np.mean(z.var(0,ddof=1)))
        for k,axis in enumerate('xyz'):
            rows.append(dict(route=n,task=src,axis=axis,local=np.mean(loss,0)[k],lagged=np.mean(prev,0)[k],rolling=np.mean(rolling,0)[k],past=np.mean(past,0)[k]))
        rel=np.zeros(N);scales=np.array(scales)
        for i in range(1,N):
            if not np.isfinite(d["f"][i-1:i+1]).all():continue
            l,m,r=edge[i-1:i+2];t0,t1=d['poses'][2*i-1,0],d['poses'][2*i+1,0]
            lo=max(0,tt.searchsorted(l,'right')-1);hi=tt.searchsorted(r)
            start=np.maximum(tt[lo:hi],l);stop=np.minimum(np.r_[tt[lo+1:hi],r],r)
            def integ(x):
                # Primitive of triangular weight of acceleration in consecutive mean velocities.
                return np.where(x<m,.5*(x-l)**2/(m-l),.5*(r-l)-.5*(r-x)**2/(r-m))
            if src=='acc_hf':
                c=integ(stop)-integ(start);prior=.12**2*(d['t'][i]-d['t'][i-1])
            else:
                c=np.maximum(0,np.minimum(stop,t1)-np.maximum(start,t0));prior=.0015**2
            var=np.sum(c*c*np.where(start<m,scales[i-1],scales[i]))
            rel[i]=var/prior
        ratios.append(rel)
    return rows,ratios
def trial(n):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);s=d['s']
    rows,(av,gv)=local(n,d,a)
    np.savez_compressed(P/'data'/f'{n}-ratio.npz',av=av,gv=gv)
    one=np.ones_like(av)
    # Sensitivity experiment. Nominal variance is retained as a floor.
    w1,w2=1/(1+gv),1/(1+av)
    result=[]
    b=estimate(d['z'],d['h'],'base')
    for key,w in [('prop_gyro',np.c_[w1,one,one]),('prop_acc',np.c_[one,w2,one]),('prop_both',np.c_[w1,w2,one])]:
        p=apply(a,d,w,b,s);r=e.score(a,p); m,v=independent(a,p)
        assert r['paired']==m and abs(r['ape']-v)<1.e-6
        np.savez_compressed(out/f'{n}-{key}.npz',p=p,w=w)
        result.append(dict(route=n,model=key,**r))
    print(n, np.round([np.median(av),np.median(gv)],4),[round(float(r['ape']),6) for r in result],flush=True)
    return rows,result
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=list(pool.map(trial,routes))
    savecsv('packets.csv',sum((v[0] for v in outrows),[]));savecsv('propagated.csv',sum((v[1] for v in outrows),[]))
