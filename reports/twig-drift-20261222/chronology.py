from drift import quality
from locked import correction
import json
"""Circularly shift only the signed visual contribution. Diagnostic, never used online."""
from stress import policy
from blend import Replay,read,np,spin,save,ProcessPoolExecutor
def one_route(n):
    w=Replay(n,[421]);rows=read('signals/'+n+'.csv')
    p,dg,dv=policy(rows)
    p=p*quality(rows,json.load(open("prior.json")))[0]
    valid=np.flatnonzero(dg!=0)
    ctrl=correction(rows,json.load(open("prior.json")),False)
    rng=np.random.default_rng(4137)
    shifts=np.r_[0,rng.choice(np.arange(1,len(valid)),size=min(len(valid)-1,39),replace=False)]
    for shift in shifts:
        x=dv.copy()
        x[valid]=np.roll(dv[valid],shift)
        w.evaluate('rotate'+str(shift),spin(w.b,rows,ctrl+p*x))
        w.results[-1].update(offset=int(shift))
        save('trace/'+n+'-chronology.csv',w.results)
    return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('chronology.csv',sum(pool.map(one_route,['sand','ponds','m3ed','city']),[]))
