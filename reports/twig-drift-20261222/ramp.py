"""Fresh ramp check without any change of the parameters learned on six records."""
from locked import correction
from bias_stress import inject
from blend import *
def one(n):
    w=Replay(n,[421]);c=json.load(open('prior.json'))
    for b,f in [(0,0),(.1,0),(-.1,0),(0,.01),(0,-.01)]:
        raw=w.raw+np.linspace(0,1,len(w.raw))[:,None]*(inject(w,b,f)-w.raw)
        rows=inputs(n,w.ref,w.b,w.K,w.T,raw)
        d=correction(rows,c)
        w.evaluate('ramp',spin(w.b,rows,d));r=w.results[-1]
        r.update(bias=b,factor=f,pct=100*(r['ape']/w.expected[421]-1))
    save('trace/'+n+'-ramp.csv',w.results);return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('ramp.csv',sum(pool.map(one,ALL),[]))
