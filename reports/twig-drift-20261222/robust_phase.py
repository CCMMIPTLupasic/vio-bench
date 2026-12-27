from locked import correction
from stress import offsets
from restarts import reset
from blend import *
def average(w,sets,label,c):
    angles=[correction(x,c)for x in sets]
    w.evaluate(label,spin(w.b,sum(sets,[]),np.concatenate(angles)/len(sets)))
def one(n):
    w=Replay(n);c=json.load(open('prior.json'))
    rows=[read(f'shift/{n}{i}-obs.csv')for i in range(8)]
    average(w,rows,'grid8',c)
    w.w={421:w.w[421]}
    for step in (2,4):
        for i in range(step):
            average(w,rows[i::step],f'grid{8//step}_{i}',c)
    for r in w.results:r.update(start=0,pct=100*(r['ape']/w.expected[r['seed']]-1))
    out=w.results.copy()
    for f in (.25,.5,.75):
        v,j=reset(n,f);a=[offsets(n,v,j,i)for i in range(8)]
        average(v,a,'grid8',c)
        r=v.results[-1];r.update(start=f,pct=100*(r['ape']/v.expected[421]-1));out.append(r)
    save('trace/'+n+'-overlap.csv',out);return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('overlap.csv',sum(pool.map(one,['sand','ponds','m3ed','city']),[]))
