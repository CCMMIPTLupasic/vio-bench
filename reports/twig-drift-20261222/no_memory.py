"""Follow-up disturbance test after choosing the guarded update law."""
from confirm import correction
from bias_stress import inject
from blend import *
def one(n):
    w=Replay(n,[421]);results=[]
    c=json.load(open('prior.json'))
    for b,f in [(0,0),(.05,0),(-.05,0),(0,.005),(0,-.005)]:
        raw=inject(w,b,f)
        raw[:len(raw)//3]=w.raw[:len(raw)//3]
        rows=inputs(n,w.ref,w.b,w.K,w.T,raw)
        d=correction(rows,c)
        w.evaluate('step',spin(w.b,rows,d));r=w.results[-1]
        r.update(bias=b,factor=f,pct=100*(r['ape']/w.expected[421]-1))
    save('trace/'+n+'-no_memory.csv',w.results);return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('no_memory.csv',sum(pool.map(one,FOUR),[]))
