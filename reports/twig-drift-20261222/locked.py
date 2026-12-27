"""Re-estimate integrated systematic disagreement. Always use same parameters and RAW IMU."""
from memory import posterior,gain_c
from drift import quality
from stress import policy,offsets
from restarts import reset
from blend import *
def correction(rows,c,visual=True):
    p,dg,dv=policy(rows)
    q,_=quality(rows,c);m=p*q
    active=np.array([np.isfinite(float(r['far']))and float(r['speed'])>=.5 for r in rows])
    z=np.array([float(r['diff'])+gain_c*float(r['turn'])for r in rows])
    b,_=posterior(rows,c,m*active,z,'adaptive')
    return np.diff(np.cumsum(m*(dg+dv if visual else dg))-b,prepend=0.)
def full(n):
    w=Replay(n);c=json.load(open('prior.json'))
    rows=read('signals/'+n+'.csv')
    for tag in ['control','filtered']:
        d=correction(rows,c,tag=='filtered')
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
        v.evaluate('filtered',spin(v.b,a,correction(a,c)))
        r=v.results[-1];r.update(start=f,pct=100*(r['ape']/v.expected[421]-1));out.append(r)
    save('trace/'+n+'-locked.csv',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('locked.csv',sum(pool.map(full,['sand','ponds','m3ed','city']+ALL[4:]),[]))
