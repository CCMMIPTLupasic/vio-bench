"""One fixed guarded rule including bias/rate evidence. Evaluate restarts, calibration and shifts."""
from drift import quality
from stress import policy,offsets
from restarts import reset
from blend import *
def correction(rows,c,visual=True):
    p,dg,dv=policy(rows)
    q,_=quality(rows,c)
    return p*q*(dg+dv if visual else dg)
def full(n):
    w=Replay(n);c=json.load(open('prior.json'))
    rows=read('signals/'+n+'.csv')
    for tag in ['control','guarded']:
        d=correction(rows,c,tag=='guarded')
        w.evaluate(tag,spin(w.b,rows,d))
    w.w={421:w.w[421]}
    if n in FOUR:
        for i in range(1,8):
            x=read('shift/'+n+str(i)+'-obs.csv')
            w.evaluate('phase'+str(i),spin(w.b,x,correction(x,c)))
    for r in w.results:r.update(start=0,pct=100*(r['ape']/w.expected[r['seed']]-1))
    out=w.results.copy()
    for f in (.25,.5,.75):
        v,j=reset(n,f);a=offsets(n,v,j,(-j)%8)
        v.evaluate('guarded',spin(v.b,a,correction(a,c)))
        r=v.results[-1];r.update(start=f,pct=100*(r['ape']/v.expected[421]-1));out.append(r)
    save('trace/'+n+'-confirm.csv',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('confirm.csv',sum(pool.map(full,['sand','ponds','m3ed','city']+ALL[4:]),[]))
