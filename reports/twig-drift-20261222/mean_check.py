from stress import policy
from blend import *
def controls(rows):
    p,dg,dv=policy(rows)
    dt=np.array([float(r['dt'])for r in rows])
    ix=dg!=0
    correction=(dv/dt)[ix]
    moving=np.zeros(len(dg));oracle=moving.copy()
    # Leave the current observation out of the running estimate. No future samples.
    moving[ix]=np.r_[0.,np.cumsum(correction)[:-1]]/np.maximum(np.arange(len(correction)),1)*dt[ix]
    oracle[ix]=correction.mean()*dt[ix]
    return dict(past=p*(dg+moving),residual=p*(dg+dv-moving),oracle=p*(dg+oracle),centered=p*(dg+dv-oracle))
def trial(n):
    w=Replay(n);rows=read('signals/'+n+'.csv')
    for name,d in controls(rows).items():
        w.evaluate(name,spin(w.b,rows,d))
    save('trace/'+n+'-mean.csv',w.results);return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('mean.csv',sum(pool.map(trial,['sand','ponds','m3ed','city']),[]))
