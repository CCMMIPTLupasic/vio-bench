from signals import *
from stream_clock import RelativeClock,optical_rotation
from time import perf_counter_ns
import cv2
cv2.setNumThreads(1)
def test(n):
    a=data(n);s=a['stamps'];w=a['rates'];t=a['t'];C=R.from_matrix(a['T'][:3,:3])
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    filt=RelativeClock();trace=[];cost=[]
    for i,(l,r)in enumerate(zip(t[:-1],t[1:])):
        k=max(0,s.searchsorted(l-.016,'right')-1);m=s.searchsorted(r+.016)+1
        trace.append(filt.value())
        t0=perf_counter_ns()
        v=optical_rotation(a['K'],C,obs[i//2],i%2)
        t1=perf_counter_ns()
        filt.observe(l,r,s[k:m],w[k:m],v)
        t2=perf_counter_ns()
        cost.append(np.array([t1-t0,t2-t1])*1.e-6)
    d=np.array(trace)-np.load('clocks/'+n+'.npz')['pnp'][:,:2]
    error=np.max(abs(d))*1.e3
    c=np.array(cost)
    print(n,len(cost),error,flush=True)
    return dict(route=n,steps=len(t)-1,accepted=filt.count,max_ms=error,pnp_ms=c[:,0].mean(),filter_ms=c[:,1].mean(),p95_ms=np.percentile(c.sum(1),95))
if __name__=='__main__':
    r=list(map(test,ALL+SPOT));save('stream_check.csv',r)
    assert max(x['max_ms']for x in r)<1.e-5
