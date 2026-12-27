"""Only perturb the input of the extra scale observer. Compare its internal estimate, not post-fusion APE."""
from posterior import *
from summary import read
from sensitivity import bank
def test(n):
    a,g,t,z=load(n);clock=t[1:]-t[0]
    results=[]
    def estimate_b(g):
        return np.stack((estimate(a,g,t)[:,0],grid(a,g,t)[:,0],bank(a,g,t,raw=True)[0][:,-2]),1)
    original=estimate_b(g)
    ref=[v for v in read('perturbations') if v['route']==n]
    for tag in ('short','long','white','combined','depth+'):
        changed=g.copy()
        ok=np.zeros(len(g),bool);start=clock[-1]/2.
        for r in ref:
            if r['kind']!=tag:continue
            k=int(r['packet'])
            if clock[k]<start:continue
            ok[k]=True
            changed[k,0]=(1+g[k,0])*(1+float(r['scale']))-1.
            changed[k,1]=(g[k,1]/(1+g[k,0])+float(r['beta']))*(1+changed[k,0])
            changed[k,2]+=float(r['delta_se'])
            if r['valid']=='0':changed[k,6]=0
        alt=estimate_b(changed)
        assert np.allclose(alt[clock<start],original[clock<start])
        rel=(alt-original)/(1.+original)
        late=ok&(clock>=start+10.)
        if not late.any():continue
        truth=1/.95-1 if tag in ('short','combined') else (1/1.05-1 if tag=='long' else 0.)
        for i,name in enumerate(('previous','dynamic_mean','auto')):
            value=rel[late,i]
            results.append(dict(route=n,model=name,kind=tag,packets=len(value),expected=truth,
                       median=np.median(value),med_error=np.median(abs(value-truth)),p95_error=np.percentile(abs(value-truth),95)))
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        save('stress.csv',sum(pool.map(test,ROUTES),[]))
